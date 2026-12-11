"""Targeted entity-cluster inference for latent-validity comparisons."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from .common import summarise_paired_distribution


@dataclass
class FoldCriterionData:
    fold_id: int
    unit_ids: np.ndarray
    candidate: np.ndarray
    reference: np.ndarray
    criterion: np.ndarray


@dataclass
class FoldPairedValues:
    fold_id: int
    unit_ids: np.ndarray
    candidate: np.ndarray
    reference: np.ndarray


def _correlation(x: np.ndarray, y: np.ndarray, method: str) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    x = np.asarray(x[mask], dtype=float)
    y = np.asarray(y[mask], dtype=float)
    if x.size < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return float("nan")
    if method == "spearman":
        return float(spearmanr(x, y).statistic)
    if method == "pearson":
        return float(pearsonr(x, y).statistic)
    raise ValueError(f"Unsupported correlation method: {method}")


def _mean_finite(values: list[float]) -> float:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else float("nan")


def _criterion_estimates(
    folds: list[FoldCriterionData], method: str
) -> tuple[float, float]:
    candidate = [_correlation(fold.candidate, fold.criterion, method) for fold in folds]
    reference = [_correlation(fold.reference, fold.criterion, method) for fold in folds]
    return _mean_finite(candidate), _mean_finite(reference)


def _global_cluster_bootstrap_correlations(
    folds: list[FoldCriterionData],
    method: str,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    units = np.unique(np.concatenate([fold.unit_ids for fold in folds]))
    unit_to_index = {unit: index for index, unit in enumerate(units.tolist())}
    positions: list[np.ndarray] = []
    for fold in folds:
        position = np.full(units.size, -1, dtype=np.int64)
        for row, unit in enumerate(fold.unit_ids.tolist()):
            position[unit_to_index[unit]] = row
        positions.append(position)
    differences = np.full(n_bootstrap, np.nan, dtype=float)
    for replicate in range(n_bootstrap):
        sampled = rng.integers(0, units.size, size=units.size)
        candidate_fold: list[float] = []
        reference_fold: list[float] = []
        for fold, position in zip(folds, positions):
            selected = position[sampled]
            selected = selected[selected >= 0]
            candidate_fold.append(
                _correlation(fold.candidate[selected], fold.criterion[selected], method)
            )
            reference_fold.append(
                _correlation(fold.reference[selected], fold.criterion[selected], method)
            )
        differences[replicate] = _mean_finite(candidate_fold) - _mean_finite(
            reference_fold
        )
    return differences, int(units.size)


def _fold_stratified_bootstrap_correlations(
    folds: list[FoldCriterionData],
    method: str,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    differences = np.full(n_bootstrap, np.nan, dtype=float)
    for replicate in range(n_bootstrap):
        candidate_fold: list[float] = []
        reference_fold: list[float] = []
        for fold in folds:
            selected = rng.integers(
                0, fold.unit_ids.size, size=fold.unit_ids.size
            )
            candidate_fold.append(
                _correlation(fold.candidate[selected], fold.criterion[selected], method)
            )
            reference_fold.append(
                _correlation(fold.reference[selected], fold.criterion[selected], method)
            )
        differences[replicate] = _mean_finite(candidate_fold) - _mean_finite(
            reference_fold
        )
    return differences, int(sum(fold.unit_ids.size for fold in folds))


def _analyse_correlation(
    *,
    dataset: str,
    comparison_id: str,
    candidate_name: str,
    reference_name: str,
    metric: str,
    method: str,
    folds: list[FoldCriterionData],
    sampling: str,
    family: str,
    scope: str,
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> tuple[dict[str, Any], np.ndarray]:
    if not folds:
        raise ValueError(f"No matched data available for {comparison_id}")
    candidate_estimate, reference_estimate = _criterion_estimates(folds, method)
    rng = np.random.default_rng(seed)
    if sampling == "global_entity_cluster":
        differences, n_units = _global_cluster_bootstrap_correlations(
            folds, method, n_bootstrap, rng
        )
        unit_label = "entity_cluster_shared_across_folds"
    elif sampling == "fold_stratified_entity":
        differences, n_units = _fold_stratified_bootstrap_correlations(
            folds, method, n_bootstrap, rng
        )
        unit_label = "entity_cluster_stratified_by_fold"
    else:
        raise ValueError(f"Unsupported latent sampling scheme: {sampling}")
    row = summarise_paired_distribution(
        section="latent_construct",
        dataset=dataset,
        comparison_id=comparison_id,
        candidate=candidate_name,
        reference=reference_name,
        metric=metric,
        candidate_estimate=candidate_estimate,
        reference_estimate=reference_estimate,
        bootstrap_differences=differences,
        direction="higher",
        family=family,
        scope=scope,
        sampling_unit=unit_label,
        n_units=n_units,
        confidence=confidence,
    )
    return row, differences


def load_item_difficulty_folds(
    *,
    latent_report: str | Path,
    irt_run: str | Path,
    candidate: str,
    reference: str,
    irt_model: str = "IRT_1PL",
) -> list[FoldCriterionData]:
    stats = pd.read_csv(Path(latent_report) / "difficulty_item_stats.csv")
    value = "canonical_difficulty_initial_memory"
    required = {"fold_id", "question_id", "model_tag", value}
    if not required.issubset(stats.columns):
        raise ValueError(f"Item statistics lack columns: {sorted(required - set(stats))}")
    candidate_frame = stats[stats["model_tag"] == candidate][
        ["fold_id", "question_id", value]
    ].rename(columns={value: "candidate"})
    reference_frame = stats[stats["model_tag"] == reference][
        ["fold_id", "question_id", value]
    ].rename(columns={value: "reference"})
    neural = candidate_frame.merge(
        reference_frame, on=["fold_id", "question_id"], how="inner"
    )
    folds: list[FoldCriterionData] = []
    for fold_id, frame in neural.groupby("fold_id"):
        params_path = (
            Path(irt_run)
            / "folds"
            / f"fold_{int(fold_id)}"
            / irt_model
            / "item_params.csv"
        )
        if not params_path.exists():
            raise FileNotFoundError(f"Missing IRT item parameters: {params_path}")
        params = pd.read_csv(params_path)
        if "train_count" in params:
            params = params[params["train_count"] > 0]
        merged = frame.merge(
            params[["question_id", "difficulty"]],
            on="question_id",
            how="inner",
        ).dropna(subset=["candidate", "reference", "difficulty"])
        folds.append(
            FoldCriterionData(
                fold_id=int(fold_id),
                unit_ids=merged["question_id"].to_numpy(dtype=np.int64),
                candidate=merged["candidate"].to_numpy(dtype=float),
                reference=merged["reference"].to_numpy(dtype=float),
                criterion=merged["difficulty"].to_numpy(dtype=float),
            )
        )
    return folds


def load_kc_difficulty_folds(
    *,
    latent_report: str | Path,
    learning_run: str | Path,
    candidate: str,
    reference: str,
    learning_model: str = "PFA",
) -> list[FoldCriterionData]:
    stats = pd.read_csv(Path(latent_report) / "difficulty_kc_aggregates.csv")
    candidate_frame = stats[stats["model_tag"] == candidate][
        ["fold_id", "kc_id", "neural_kc_difficulty"]
    ].rename(columns={"neural_kc_difficulty": "candidate"})
    reference_frame = stats[stats["model_tag"] == reference][
        ["fold_id", "kc_id", "neural_kc_difficulty"]
    ].rename(columns={"neural_kc_difficulty": "reference"})
    neural = candidate_frame.merge(
        reference_frame, on=["fold_id", "kc_id"], how="inner"
    )
    folds: list[FoldCriterionData] = []
    for fold_id, frame in neural.groupby("fold_id"):
        params_path = (
            Path(learning_run)
            / "folds"
            / f"fold_{int(fold_id)}"
            / learning_model
            / "kc_params.csv"
        )
        if not params_path.exists():
            raise FileNotFoundError(f"Missing learning-factor parameters: {params_path}")
        params = pd.read_csv(params_path)
        if "train_opportunities" in params:
            params = params[params["train_opportunities"] > 0]
        merged = frame.merge(
            params[["kc_id", "kc_difficulty"]], on="kc_id", how="inner"
        ).dropna(subset=["candidate", "reference", "kc_difficulty"])
        folds.append(
            FoldCriterionData(
                fold_id=int(fold_id),
                unit_ids=merged["kc_id"].to_numpy(dtype=np.int64),
                candidate=merged["candidate"].to_numpy(dtype=float),
                reference=merged["reference"].to_numpy(dtype=float),
                criterion=merged["kc_difficulty"].to_numpy(dtype=float),
            )
        )
    return folds


def _load_irt_student_criterion(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing IRT diagnostics: {path}")
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    records = payload.get("records", []) if isinstance(payload, dict) else payload
    rows = [
        {
            "student_id": int(record["student_id"]),
            "criterion": float(np.asarray(record["theta_posthoc"]).reshape(-1)[0]),
        }
        for record in records
    ]
    return pd.DataFrame(rows)


def load_ability_folds(
    *,
    latent_report: str | Path,
    irt_run: str | Path,
    candidate: str,
    reference: str,
    ability_field: str = "effective_ability_mean",
    irt_model: str = "IRT_1PL",
) -> list[FoldCriterionData]:
    stats = pd.read_csv(Path(latent_report) / "student_proficiency_summaries.csv")
    candidate_frame = stats[stats["model_tag"] == candidate][
        ["fold_id", "student_id", ability_field]
    ].rename(columns={ability_field: "candidate"})
    reference_frame = stats[stats["model_tag"] == reference][
        ["fold_id", "student_id", ability_field]
    ].rename(columns={ability_field: "reference"})
    neural = candidate_frame.merge(
        reference_frame, on=["fold_id", "student_id"], how="inner"
    )
    folds: list[FoldCriterionData] = []
    for fold_id, frame in neural.groupby("fold_id"):
        criterion = _load_irt_student_criterion(
            Path(irt_run)
            / "folds"
            / f"fold_{int(fold_id)}"
            / irt_model
            / "diagnostics.pkl"
        )
        merged = frame.merge(criterion, on="student_id", how="inner").dropna(
            subset=["candidate", "reference", "criterion"]
        )
        folds.append(
            FoldCriterionData(
                fold_id=int(fold_id),
                unit_ids=merged["student_id"].to_numpy(dtype=np.int64),
                candidate=merged["candidate"].to_numpy(dtype=float),
                reference=merged["reference"].to_numpy(dtype=float),
                criterion=merged["criterion"].to_numpy(dtype=float),
            )
        )
    return folds


def _global_cluster_bootstrap_means(
    folds: list[FoldPairedValues],
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    units = np.unique(np.concatenate([fold.unit_ids for fold in folds]))
    unit_to_index = {unit: index for index, unit in enumerate(units.tolist())}
    positions: list[np.ndarray] = []
    for fold in folds:
        position = np.full(units.size, -1, dtype=np.int64)
        for row, unit in enumerate(fold.unit_ids.tolist()):
            position[unit_to_index[unit]] = row
        positions.append(position)
    differences = np.full(n_bootstrap, np.nan, dtype=float)
    for replicate in range(n_bootstrap):
        sampled = rng.integers(0, units.size, size=units.size)
        candidate_fold: list[float] = []
        reference_fold: list[float] = []
        for fold, position in zip(folds, positions):
            selected = position[sampled]
            selected = selected[selected >= 0]
            candidate_fold.append(float(np.mean(fold.candidate[selected])))
            reference_fold.append(float(np.mean(fold.reference[selected])))
        differences[replicate] = _mean_finite(candidate_fold) - _mean_finite(
            reference_fold
        )
    return differences, int(units.size)


def analyse_doa(
    *,
    dataset: str,
    latent_report: str | Path,
    candidate: str,
    reference: str,
    spec: Mapping[str, Any],
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> tuple[dict[str, Any], np.ndarray]:
    frame = pd.read_csv(Path(latent_report) / "doa_by_kc.csv")
    score_name = str(spec.get("score_name", "neural_raw_mastery"))
    frame = frame[frame["score_name"] == score_name]
    candidate_frame = frame[frame["model_tag"] == candidate][
        ["fold_id", "kc_id", "doa"]
    ].rename(columns={"doa": "candidate"})
    reference_frame = frame[frame["model_tag"] == reference][
        ["fold_id", "kc_id", "doa"]
    ].rename(columns={"doa": "reference"})
    paired = candidate_frame.merge(
        reference_frame, on=["fold_id", "kc_id"], how="inner"
    ).dropna(subset=["candidate", "reference"])
    folds = [
        FoldPairedValues(
            fold_id=int(fold_id),
            unit_ids=group["kc_id"].to_numpy(dtype=np.int64),
            candidate=group["candidate"].to_numpy(dtype=float),
            reference=group["reference"].to_numpy(dtype=float),
        )
        for fold_id, group in paired.groupby("fold_id")
    ]
    if not folds:
        raise ValueError("No paired KC-level DOA values were found")
    candidate_estimate = _mean_finite(
        [float(np.mean(fold.candidate)) for fold in folds]
    )
    reference_estimate = _mean_finite(
        [float(np.mean(fold.reference)) for fold in folds]
    )
    differences, n_units = _global_cluster_bootstrap_means(
        folds, n_bootstrap, np.random.default_rng(seed)
    )
    row = summarise_paired_distribution(
        section="latent_plausibility",
        dataset=dataset,
        comparison_id=str(spec["id"]),
        candidate=candidate,
        reference=reference,
        metric="doa_macro_kc",
        candidate_estimate=candidate_estimate,
        reference_estimate=reference_estimate,
        bootstrap_differences=differences,
        direction="higher",
        family=str(spec["family"]),
        scope=str(spec.get("scope", "exploratory")),
        sampling_unit="kc_cluster_shared_across_folds",
        n_units=n_units,
        confidence=confidence,
    )
    return row, differences


def analyse_latent_constructs(
    *,
    dataset: str,
    latent_report: str | Path,
    irt_run: str | Path,
    learning_run: str | Path,
    candidate: str,
    reference: str,
    specs: list[Mapping[str, Any]],
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    rows: list[dict[str, Any]] = []
    distributions: dict[str, np.ndarray] = {}
    loaders: dict[str, Callable[..., list[FoldCriterionData]]] = {
        "item_difficulty": load_item_difficulty_folds,
        "kc_difficulty": load_kc_difficulty_folds,
        "ability": load_ability_folds,
    }
    for offset, spec in enumerate(specs):
        kind = str(spec["kind"])
        if kind == "doa":
            row, distribution = analyse_doa(
                dataset=dataset,
                latent_report=latent_report,
                candidate=candidate,
                reference=reference,
                spec=spec,
                n_bootstrap=n_bootstrap,
                confidence=confidence,
                seed=seed + offset,
            )
        else:
            loader = loaders.get(kind)
            if loader is None:
                raise ValueError(f"Unknown latent analysis kind: {kind}")
            loader_args: dict[str, Any] = {
                "latent_report": latent_report,
                "candidate": candidate,
                "reference": reference,
            }
            if kind in {"item_difficulty", "ability"}:
                loader_args["irt_run"] = irt_run
            if kind == "kc_difficulty":
                loader_args["learning_run"] = learning_run
            folds = loader(**loader_args)
            row, distribution = _analyse_correlation(
                dataset=dataset,
                comparison_id=str(spec["id"]),
                candidate_name=candidate,
                reference_name=reference,
                metric=str(spec["metric"]),
                method=str(spec.get("correlation", "spearman")),
                folds=folds,
                sampling=str(spec["sampling"]),
                family=str(spec["family"]),
                scope=str(spec.get("scope", "confirmatory")),
                n_bootstrap=n_bootstrap,
                confidence=confidence,
                seed=seed + offset,
            )
        rows.append(row)
        distributions[f"{dataset}__{spec['id']}__{row['metric']}"] = distribution
    return rows, distributions
