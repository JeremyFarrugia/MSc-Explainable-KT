"""Repeated-partition performance and latent-reproducibility analyses.

The declared repetitions reuse the same evaluation students under different
outer-fold assignments and fitting seeds. Performance inference therefore
resamples student identities shared across repetitions. The small fixed seed
set is summarised descriptively rather than treated as a random sample of all
possible seeds.
"""

from __future__ import annotations

import pickle
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .common import percentile_interval, read_json, summarise_paired_distribution
from .latent import _correlation
from .predictive import PreparedPredictionMetrics, _stratified_cluster_counts


def _check_repetition_fit_scope(
    repetition_batches: Mapping[str, str | Path], models: list[str]
) -> None:
    """Fail closed if a PEBG-scope correction is mixed into one seed audit."""
    for model in models:
        scopes = {}
        for seed, batch in repetition_batches.items():
            metadata_path = Path(batch) / model / "run_metadata.json"
            if metadata_path.exists():
                metadata = read_json(metadata_path)
                scopes[str(seed)] = metadata.get(
                    "pebg_train_scope", "outer_train_precomputed_v1"
                )
        if len(set(scopes.values())) > 1:
            raise ValueError(
                f"{model}: PEBG training scope differs across repetition seeds: {scopes}"
            )


def _record_length(record: Mapping[str, Any]) -> int:
    candidates = [int(record.get("seq_len", 0))]
    for key in ("actual_response", "pred_response", "q_ids"):
        if key in record:
            candidates.append(int(np.asarray(record[key]).reshape(-1).size))
    positive = [value for value in candidates if value > 0]
    return min(positive) if positive else 0


def _fold_ids(model_dir: Path) -> list[int]:
    summary = read_json(model_dir / "summary_metrics.json")
    fold_ids = sorted(int(value) for value in summary.get("fold_ids", []))
    if not fold_ids:
        raise ValueError(f"No fold IDs recorded in {model_dir / 'summary_metrics.json'}")
    return fold_ids


def _legacy_fold_student_ids(model_dir: Path, fold_id: int) -> list[int]:
    """Recover pre-explicit-ID diagnostics from the frozen split snapshot.

    Evaluation loaders preserve the sorted ``test_student_ids`` supplied by
    ``_fold_student_ids``. Count validation below makes this fallback fail
    closed if an artifact was generated with a different ordering contract.
    """

    manifest = read_json(model_dir / "split_manifest_snapshot.json")
    metadata_path = model_dir / "run_metadata.json"
    metadata = read_json(metadata_path) if metadata_path.exists() else {}
    pool = str(metadata.get("pool", "eval"))
    return sorted(
        int(student["student_id"])
        for student in manifest["students"]
        if str(student["pool"]) == pool and int(student["fold_id"]) == fold_id
    )


def load_records_by_student(
    ablation_batch: str | Path,
    model: str,
) -> tuple[dict[int, dict[str, Any]], str]:
    """Load one held-out record per student, supporting legacy seed-42 files."""

    model_dir = Path(ablation_batch) / model
    records_by_student: dict[int, dict[str, Any]] = {}
    id_sources: set[str] = set()
    for fold_id in _fold_ids(model_dir):
        diagnostics_path = model_dir / "folds" / f"fold_{fold_id}" / "diagnostics.pkl"
        if not diagnostics_path.exists():
            raise FileNotFoundError(f"Missing neural diagnostics: {diagnostics_path}")
        with diagnostics_path.open("rb") as handle:
            payload = pickle.load(handle)
        records = payload.get("records") if isinstance(payload, dict) else payload
        if not isinstance(records, list):
            raise ValueError(f"Unexpected diagnostics schema in {diagnostics_path}")

        if records and all("student_id" in record for record in records):
            student_ids = [int(record["student_id"]) for record in records]
            id_sources.add("explicit")
        else:
            student_ids = _legacy_fold_student_ids(model_dir, fold_id)
            if len(student_ids) != len(records):
                raise ValueError(
                    f"Fold {fold_id}: cannot recover legacy student IDs; "
                    f"manifest has {len(student_ids)} test students but diagnostics "
                    f"contain {len(records)} records"
                )
            id_sources.add("split_manifest_order")
        if len(set(student_ids)) != len(student_ids):
            raise ValueError(f"Fold {fold_id}: duplicate student IDs in diagnostics")
        for student_id, record in zip(student_ids, records):
            if student_id in records_by_student:
                raise ValueError(f"Student {student_id} occurs in more than one held-out fold")
            records_by_student[student_id] = record
    if not records_by_student:
        raise ValueError(f"No held-out diagnostic records found for {model}")
    return records_by_student, "+".join(sorted(id_sources))


def _validate_record_pair(
    candidate: Mapping[str, Any],
    reference: Mapping[str, Any],
    label: str,
) -> int:
    n_candidate = _record_length(candidate)
    n_reference = _record_length(reference)
    if n_candidate != n_reference or n_candidate <= 0:
        raise ValueError(f"{label}: candidate/reference sequence lengths differ")
    n = n_candidate
    candidate_target = np.asarray(candidate["actual_response"], dtype=float).reshape(-1)[:n]
    reference_target = np.asarray(reference["actual_response"], dtype=float).reshape(-1)[:n]
    if not np.array_equal(candidate_target, reference_target):
        raise ValueError(f"{label}: candidate/reference targets are misaligned")
    if "q_ids" in candidate and "q_ids" in reference:
        candidate_qids = np.asarray(candidate["q_ids"]).reshape(-1)[:n]
        reference_qids = np.asarray(reference["q_ids"]).reshape(-1)[:n]
        if not np.array_equal(candidate_qids, reference_qids):
            raise ValueError(f"{label}: candidate/reference item sequences differ")
    return n


def _prepare_seed_predictions(
    *,
    batch: Path,
    candidate: str,
    reference: str,
) -> tuple[
    dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], str
]:
    candidate_records, candidate_source = load_records_by_student(batch, candidate)
    reference_records, reference_source = load_records_by_student(batch, reference)
    if candidate_records.keys() != reference_records.keys():
        raise ValueError(f"{batch}: candidate/reference held-out student IDs differ")
    prepared: dict[
        int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = {}
    for student_id in sorted(candidate_records):
        candidate_record = candidate_records[student_id]
        reference_record = reference_records[student_id]
        n = _validate_record_pair(
            candidate_record, reference_record, f"{batch.name}:student_{student_id}"
        )
        prepared[student_id] = (
            np.asarray(candidate_record["actual_response"], dtype=float).reshape(-1)[:n],
            np.asarray(candidate_record["pred_response"], dtype=float).reshape(-1)[:n],
            np.asarray(reference_record["pred_response"], dtype=float).reshape(-1)[:n],
            np.asarray(candidate_record.get("q_ids", np.arange(n))).reshape(-1)[:n],
        )
    return prepared, f"candidate={candidate_source};reference={reference_source}"


def _metric_objects(
    seed_predictions: Mapping[
        int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ],
) -> tuple[PreparedPredictionMetrics, PreparedPredictionMetrics, list[int]]:
    students = sorted(seed_predictions)
    targets: list[np.ndarray] = []
    candidate: list[np.ndarray] = []
    reference: list[np.ndarray] = []
    clusters: list[np.ndarray] = []
    for cluster_id, student_id in enumerate(students):
        target, candidate_prob, reference_prob, _ = seed_predictions[student_id]
        targets.append(target)
        candidate.append(candidate_prob)
        reference.append(reference_prob)
        clusters.append(np.full(target.size, cluster_id, dtype=np.int64))
    target_array = np.concatenate(targets)
    cluster_array = np.concatenate(clusters)
    return (
        PreparedPredictionMetrics(
            target_array, np.concatenate(candidate), cluster_array, len(students)
        ),
        PreparedPredictionMetrics(
            target_array, np.concatenate(reference), cluster_array, len(students)
        ),
        students,
    )


def analyse_repeated_performance(
    *,
    dataset: str,
    repetition_batches: Mapping[str, str | Path],
    comparison: Mapping[str, Any],
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, np.ndarray],
]:
    """Pool fixed repetitions while clustering all copies of each student."""

    candidate = str(comparison["candidate"])
    reference = str(comparison["reference"])
    comparison_id = str(comparison["id"])
    metric_specs = list(comparison["metrics"])
    metric_names = [str(spec["name"]) for spec in metric_specs]
    _check_repetition_fit_scope(repetition_batches, [candidate, reference])
    by_seed: dict[
        str, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    ] = {}
    id_sources: dict[str, str] = {}
    for repetition_seed, path in repetition_batches.items():
        prepared, source = _prepare_seed_predictions(
            batch=Path(path), candidate=candidate, reference=reference
        )
        by_seed[str(repetition_seed)] = prepared
        id_sources[str(repetition_seed)] = source
    if len(by_seed) < 2:
        raise ValueError("Repeated evaluation requires at least two completed seeds")
    student_sets = [set(records) for records in by_seed.values()]
    if any(students != student_sets[0] for students in student_sets[1:]):
        raise ValueError("Evaluation-pool student membership differs across repetitions")

    # Validate that the observed sequence for a student is unchanged by the
    # fold reassignment before stacking repetitions.
    baseline_seed = next(iter(by_seed))
    for repetition_seed, records in by_seed.items():
        if repetition_seed == baseline_seed:
            continue
        for student_id in sorted(records):
            baseline_target = by_seed[baseline_seed][student_id][0]
            target = records[student_id][0]
            if not np.array_equal(baseline_target, target):
                raise ValueError(
                    f"Student {student_id}: targets differ between seeds "
                    f"{baseline_seed} and {repetition_seed}"
                )
            baseline_qids = by_seed[baseline_seed][student_id][3]
            qids = records[student_id][3]
            if not np.array_equal(baseline_qids, qids):
                raise ValueError(
                    f"Student {student_id}: item sequence differs between seeds "
                    f"{baseline_seed} and {repetition_seed}"
                )

    seed_rows: list[dict[str, Any]] = []
    for repetition_seed, records in by_seed.items():
        candidate_metrics, reference_metrics, students = _metric_objects(records)
        counts = np.ones(len(students), dtype=np.int64)
        candidate_values = candidate_metrics.evaluate(counts, metric_names)
        reference_values = reference_metrics.evaluate(counts, metric_names)
        for spec in metric_specs:
            metric = str(spec["name"])
            multiplier = 1.0 if str(spec["direction"]) == "higher" else -1.0
            difference = candidate_values[metric] - reference_values[metric]
            seed_rows.append(
                {
                    "dataset": dataset,
                    "repetition_seed": int(repetition_seed),
                    "comparison_id": comparison_id,
                    "candidate": candidate,
                    "reference": reference,
                    "metric": metric,
                    "candidate_estimate": candidate_values[metric],
                    "reference_estimate": reference_values[metric],
                    "difference": difference,
                    "improvement": multiplier * difference,
                    "n_students": len(students),
                    "student_id_source": id_sources[repetition_seed],
                }
            )

    # Stack all repetitions but assign the same cluster ID to every copy of a
    # student. This conditions on the declared fixed roots and preserves student-level
    # dependence across their repeated predictions.
    students = sorted(student_sets[0])
    student_to_cluster = {student_id: index for index, student_id in enumerate(students)}
    targets: list[np.ndarray] = []
    candidate_probs: list[np.ndarray] = []
    reference_probs: list[np.ndarray] = []
    clusters: list[np.ndarray] = []
    for records in by_seed.values():
        for student_id in students:
            target, candidate_prob, reference_prob, _ = records[student_id]
            targets.append(target)
            candidate_probs.append(candidate_prob)
            reference_probs.append(reference_prob)
            clusters.append(
                np.full(target.size, student_to_cluster[student_id], dtype=np.int64)
            )
    cluster_array = np.concatenate(clusters)
    candidate_metrics = PreparedPredictionMetrics(
        np.concatenate(targets),
        np.concatenate(candidate_probs),
        cluster_array,
        len(students),
    )
    reference_metrics = PreparedPredictionMetrics(
        np.concatenate(targets),
        np.concatenate(reference_probs),
        cluster_array,
        len(students),
    )
    observed_counts = np.ones(len(students), dtype=np.int64)
    candidate_observed = candidate_metrics.evaluate(observed_counts, metric_names)
    reference_observed = reference_metrics.evaluate(observed_counts, metric_names)
    rng = np.random.default_rng(seed)
    fold_clusters = {0: np.arange(len(students), dtype=np.int64)}
    bootstraps = {
        metric: np.full(n_bootstrap, np.nan, dtype=float) for metric in metric_names
    }
    for replicate in range(n_bootstrap):
        counts = _stratified_cluster_counts(fold_clusters, len(students), rng)
        candidate_values = candidate_metrics.evaluate(counts, metric_names)
        reference_values = reference_metrics.evaluate(counts, metric_names)
        for metric in metric_names:
            bootstraps[metric][replicate] = (
                candidate_values[metric] - reference_values[metric]
            )

    rows: list[dict[str, Any]] = []
    distributions: dict[str, np.ndarray] = {}
    for spec in metric_specs:
        metric = str(spec["name"])
        row = summarise_paired_distribution(
            section="repeated_predictive",
            dataset=dataset,
            comparison_id=comparison_id,
            candidate=candidate,
            reference=reference,
            metric=metric,
            candidate_estimate=candidate_observed[metric],
            reference_estimate=reference_observed[metric],
            bootstrap_differences=bootstraps[metric],
            direction=str(spec["direction"]),
            family=str(spec["family"]),
            scope=str(spec.get("scope", "reproducibility")),
            sampling_unit="student_cluster_shared_across_fixed_repetitions",
            n_units=len(students),
            confidence=confidence,
        )
        row["n_repetitions"] = len(by_seed)
        row["repetition_seeds"] = ",".join(by_seed)
        rows.append(row)
        distributions[f"{dataset}__repeated__{comparison_id}__{metric}"] = bootstraps[
            metric
        ]
    return rows, seed_rows, distributions


def _aggregate_measure(
    records: Mapping[int, Mapping[str, Any]],
    field: str,
    level: str,
) -> tuple[dict[Any, float], dict[Any, int]]:
    """Return entity values and their student-cluster membership."""

    values: dict[Any, list[float]] = {}
    clusters: dict[Any, int] = {}
    for student_id, record in records.items():
        if field not in record:
            continue
        n = _record_length(record)
        array = np.asarray(record[field], dtype=float)
        if level == "item":
            if "q_ids" not in record or array.ndim != 1:
                continue
            q_ids = np.asarray(record["q_ids"]).reshape(-1)[:n]
            for qid, value in zip(q_ids, array.reshape(-1)[:n]):
                if np.isfinite(value):
                    values.setdefault(int(qid), []).append(float(value))
                    clusters[int(qid)] = int(qid)
        elif level == "student":
            if array.ndim != 1:
                continue
            flat = array[:n]
            finite = flat[np.isfinite(flat)]
            if finite.size:
                values[int(student_id)] = [float(finite.mean())]
                clusters[int(student_id)] = int(student_id)
        elif level == "student_kc":
            if array.ndim != 2:
                continue
            for kc_id in range(array.shape[1]):
                finite = array[:n, kc_id]
                finite = finite[np.isfinite(finite)]
                if finite.size:
                    key = (int(student_id), int(kc_id))
                    values[key] = [float(finite.mean())]
                    clusters[key] = int(student_id)
        else:
            raise ValueError(f"Unknown reproducibility level: {level}")
    return (
        {key: float(np.mean(samples)) for key, samples in values.items()},
        clusters,
    )


def _cluster_bootstrap_correlation(
    left: np.ndarray,
    right: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    method: str,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> np.ndarray:
    unique_clusters = np.unique(cluster_ids)
    positions = {
        cluster: np.flatnonzero(cluster_ids == cluster) for cluster in unique_clusters
    }
    result = np.full(n_bootstrap, np.nan, dtype=float)
    for replicate in range(n_bootstrap):
        sampled = rng.integers(0, unique_clusters.size, size=unique_clusters.size)
        selected = np.concatenate(
            [positions[unique_clusters[index]] for index in sampled]
        )
        result[replicate] = _correlation(left[selected], right[selected], method)
    return result


def analyse_latent_reproducibility(
    *,
    dataset: str,
    repetition_batches: Mapping[str, str | Path],
    models: list[str],
    measures: list[Mapping[str, Any]],
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Estimate pairwise seed agreement for identifiable diagnostic summaries."""

    _check_repetition_fit_scope(repetition_batches, models)
    records: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    for model in models:
        for repetition_seed, path in repetition_batches.items():
            records[(model, str(repetition_seed))] = load_records_by_student(path, model)[0]

    rows: list[dict[str, Any]] = []
    distributions: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(seed)
    ordered_seeds = list(repetition_batches)
    for measure in measures:
        field = str(measure["field"])
        level = str(measure["level"])
        method = str(measure.get("correlation", "spearman"))
        measure_models = [str(value) for value in measure.get("models", models)]
        for model in measure_models:
            if model not in models:
                raise ValueError(f"Reproducibility measure references unknown model {model}")
            aggregates = {
                repetition_seed: _aggregate_measure(
                    records[(model, repetition_seed)], field, level
                )
                for repetition_seed in ordered_seeds
            }
            for seed_a, seed_b in combinations(ordered_seeds, 2):
                values_a, clusters_a = aggregates[seed_a]
                values_b, _ = aggregates[seed_b]
                keys = sorted(set(values_a) & set(values_b), key=str)
                if not keys:
                    raise ValueError(
                        f"No matched {level} values for {model}/{field}, "
                        f"seeds {seed_a} and {seed_b}"
                    )
                left = np.asarray([values_a[key] for key in keys], dtype=float)
                right = np.asarray([values_b[key] for key in keys], dtype=float)
                cluster_ids = np.asarray([clusters_a[key] for key in keys], dtype=np.int64)
                if level == "student_kc":
                    # Mastery dimensions form a profile within a student. Use
                    # mean within-student rank agreement and resample students,
                    # avoiding a misleading analysis that treats every
                    # student–KC cell as independent.
                    cluster_correlations = np.asarray(
                        [
                            _correlation(
                                left[cluster_ids == cluster],
                                right[cluster_ids == cluster],
                                method,
                            )
                            for cluster in np.unique(cluster_ids)
                        ],
                        dtype=float,
                    )
                    cluster_correlations = cluster_correlations[
                        np.isfinite(cluster_correlations)
                    ]
                    if cluster_correlations.size == 0:
                        raise ValueError(
                            f"No defined within-student correlations for {model}/{field}"
                        )
                    estimate = float(cluster_correlations.mean())
                    bootstrap = np.full(n_bootstrap, np.nan, dtype=float)
                    for replicate in range(n_bootstrap):
                        selected = rng.integers(
                            0,
                            cluster_correlations.size,
                            size=cluster_correlations.size,
                        )
                        bootstrap[replicate] = float(
                            cluster_correlations[selected].mean()
                        )
                    effective_clusters = int(cluster_correlations.size)
                    sampling_unit = "student_profile"
                else:
                    estimate = _correlation(left, right, method)
                    bootstrap = _cluster_bootstrap_correlation(
                        left,
                        right,
                        cluster_ids,
                        method=method,
                        n_bootstrap=n_bootstrap,
                        rng=rng,
                    )
                    effective_clusters = int(np.unique(cluster_ids).size)
                    sampling_unit = level
                ci_low, ci_high = percentile_interval(bootstrap, confidence)
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "field": field,
                        "level": level,
                        "correlation": method,
                        "seed_a": int(seed_a),
                        "seed_b": int(seed_b),
                        "estimate": estimate,
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "n_values": len(keys),
                        "n_clusters": effective_clusters,
                        "sampling_unit": sampling_unit,
                        "scope": "descriptive_reproducibility",
                    }
                )
                distributions[
                    f"{dataset}__reproducibility__{model}__{field}__{seed_a}_vs_{seed_b}"
                ] = bootstrap
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, pd.DataFrame(), distributions
    summary = (
        frame.groupby(["dataset", "model", "field", "level", "correlation"])
        .agg(
            n_seed_pairs=("estimate", "count"),
            agreement_mean=("estimate", "mean"),
            agreement_sd=("estimate", lambda x: x.std(ddof=0)),
            agreement_min=("estimate", "min"),
            agreement_max=("estimate", "max"),
        )
        .reset_index()
    )
    return frame, summary, distributions
