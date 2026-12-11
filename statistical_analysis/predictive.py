"""Paired student-cluster inference for held-out neural predictions."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from sklearn.linear_model import LogisticRegression

from .common import noninferiority_rows, read_json, summarise_paired_distribution


EPS = 1e-7


def _safe_unweighted_auc(targets: np.ndarray, probs: np.ndarray) -> float:
    if targets.size == 0 or np.unique(targets).size < 2:
        return float("nan")
    order = np.argsort(probs, kind="mergesort")
    y = targets[order]
    p = probs[order]
    starts = np.flatnonzero(np.r_[True, np.diff(p) != 0.0])
    positives = np.add.reduceat(y, starts)
    group_sizes = np.diff(np.r_[starts, y.size])
    negatives = group_sizes - positives
    negatives_before = np.cumsum(negatives) - negatives
    denominator = positives.sum() * negatives.sum()
    if denominator <= 0.0:
        return float("nan")
    return float(
        np.sum(positives * (negatives_before + 0.5 * negatives)) / denominator
    )


@dataclass
class PairedPredictions:
    targets: np.ndarray
    candidate_probs: np.ndarray
    reference_probs: np.ndarray
    interaction_cluster: np.ndarray
    fold_clusters: dict[int, np.ndarray]
    cluster_labels: list[str]

    @property
    def n_clusters(self) -> int:
        return len(self.cluster_labels)


def _load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing neural diagnostics: {path}")
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError(f"Unexpected diagnostics schema in {path}")
    return records


def _paired_fold_records(
    candidate: list[dict[str, Any]],
    reference: list[dict[str, Any]],
    fold_id: int,
) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    candidate_explicit = all("student_id" in record for record in candidate)
    reference_explicit = all("student_id" in record for record in reference)
    if candidate_explicit and reference_explicit:
        candidate_by_id = {int(record["student_id"]): record for record in candidate}
        reference_by_id = {int(record["student_id"]): record for record in reference}
        if candidate_by_id.keys() != reference_by_id.keys():
            raise ValueError(f"Fold {fold_id}: candidate/reference student IDs differ")
        return [
            (f"{fold_id}:{student_id}", candidate_by_id[student_id], reference_by_id[student_id])
            for student_id in sorted(candidate_by_id)
        ]
    if len(candidate) != len(reference):
        raise ValueError(
            f"Fold {fold_id}: legacy diagnostics contain different student counts"
        )
    return [
        (f"{fold_id}:legacy_{index}", candidate_record, reference_record)
        for index, (candidate_record, reference_record) in enumerate(
            zip(candidate, reference)
        )
    ]


def load_paired_predictions(
    ablation_batch: str | Path,
    candidate: str,
    reference: str,
) -> PairedPredictions:
    batch = Path(ablation_batch)
    candidate_summary = read_json(batch / candidate / "summary_metrics.json")
    reference_summary = read_json(batch / reference / "summary_metrics.json")
    fold_ids = sorted(
        set(int(value) for value in candidate_summary.get("fold_ids", []))
        & set(int(value) for value in reference_summary.get("fold_ids", []))
    )
    if not fold_ids:
        raise ValueError(f"{candidate} and {reference} have no common folds")

    targets: list[np.ndarray] = []
    candidate_probs: list[np.ndarray] = []
    reference_probs: list[np.ndarray] = []
    interaction_clusters: list[np.ndarray] = []
    cluster_labels: list[str] = []
    fold_cluster_lists: dict[int, list[int]] = {fold_id: [] for fold_id in fold_ids}

    for fold_id in fold_ids:
        candidate_records = _load_records(
            batch / candidate / "folds" / f"fold_{fold_id}" / "diagnostics.pkl"
        )
        reference_records = _load_records(
            batch / reference / "folds" / f"fold_{fold_id}" / "diagnostics.pkl"
        )
        for label, candidate_record, reference_record in _paired_fold_records(
            candidate_records, reference_records, fold_id
        ):
            candidate_target = np.asarray(
                candidate_record["actual_response"], dtype=float
            ).reshape(-1)
            reference_target = np.asarray(
                reference_record["actual_response"], dtype=float
            ).reshape(-1)
            candidate_prediction = np.asarray(
                candidate_record["pred_response"], dtype=float
            ).reshape(-1)
            reference_prediction = np.asarray(
                reference_record["pred_response"], dtype=float
            ).reshape(-1)
            n = min(
                int(candidate_record.get("seq_len", candidate_target.size)),
                int(reference_record.get("seq_len", reference_target.size)),
                candidate_target.size,
                reference_target.size,
                candidate_prediction.size,
                reference_prediction.size,
            )
            if n <= 0:
                continue
            if int(candidate_record.get("seq_len", n)) != int(
                reference_record.get("seq_len", n)
            ):
                raise ValueError(f"{label}: candidate/reference sequence lengths differ")
            if not np.array_equal(candidate_target[:n], reference_target[:n]):
                raise ValueError(f"{label}: candidate/reference targets are misaligned")
            if "q_ids" in candidate_record and "q_ids" in reference_record:
                candidate_qids = np.asarray(candidate_record["q_ids"]).reshape(-1)[:n]
                reference_qids = np.asarray(reference_record["q_ids"]).reshape(-1)[:n]
                if not np.array_equal(candidate_qids, reference_qids):
                    raise ValueError(f"{label}: candidate/reference item sequences differ")
            cluster_id = len(cluster_labels)
            cluster_labels.append(label)
            fold_cluster_lists[fold_id].append(cluster_id)
            targets.append(candidate_target[:n])
            candidate_probs.append(candidate_prediction[:n])
            reference_probs.append(reference_prediction[:n])
            interaction_clusters.append(np.full(n, cluster_id, dtype=np.int64))

    if not targets:
        raise ValueError("No paired held-out predictions were found")
    return PairedPredictions(
        targets=np.concatenate(targets),
        candidate_probs=np.concatenate(candidate_probs),
        reference_probs=np.concatenate(reference_probs),
        interaction_cluster=np.concatenate(interaction_clusters),
        fold_clusters={
            fold_id: np.asarray(values, dtype=np.int64)
            for fold_id, values in fold_cluster_lists.items()
        },
        cluster_labels=cluster_labels,
    )


class PreparedPredictionMetrics:
    """Evaluate binary metrics under arbitrary integer cluster weights."""

    def __init__(
        self,
        targets: np.ndarray,
        probs: np.ndarray,
        interaction_cluster: np.ndarray,
        n_clusters: int,
        ece_bins: int = 10,
    ) -> None:
        self.targets = np.asarray(targets, dtype=float)
        self.probs = np.clip(np.asarray(probs, dtype=float), EPS, 1.0 - EPS)
        self.clusters = np.asarray(interaction_cluster, dtype=np.int64)
        self.n_clusters = int(n_clusters)
        if not (
            self.targets.size == self.probs.size == self.clusters.size
        ):
            raise ValueError("Prediction arrays must have equal lengths")
        self.log_loss_values = -(
            self.targets * np.log(self.probs)
            + (1.0 - self.targets) * np.log(1.0 - self.probs)
        )
        self.brier_values = (self.probs - self.targets) ** 2
        self.logits = np.log(self.probs / (1.0 - self.probs))
        edges = np.linspace(0.0, 1.0, ece_bins + 1)
        self.ece_bins = np.minimum(
            np.digitize(self.probs, edges[1:-1], right=False), ece_bins - 1
        )
        self.n_ece_bins = ece_bins

        order = np.argsort(self.probs, kind="mergesort")
        self.auc_targets = self.targets[order]
        self.auc_clusters = self.clusters[order]
        sorted_probs = self.probs[order]
        self.auc_group_starts = np.flatnonzero(
            np.r_[True, np.diff(sorted_probs) != 0.0]
        )

        self.student_auc = np.full(self.n_clusters, np.nan, dtype=float)
        for cluster_id in range(self.n_clusters):
            mask = self.clusters == cluster_id
            self.student_auc[cluster_id] = _safe_unweighted_auc(
                self.targets[mask], self.probs[mask]
            )

    def _weighted_auc(self, interaction_weights: np.ndarray) -> float:
        weights = interaction_weights[np.argsort(self.probs, kind="mergesort")]
        positive = np.add.reduceat(
            weights * self.auc_targets, self.auc_group_starts
        )
        negative = np.add.reduceat(
            weights * (1.0 - self.auc_targets), self.auc_group_starts
        )
        denominator = positive.sum() * negative.sum()
        if denominator <= 0.0:
            return float("nan")
        negative_before = np.cumsum(negative) - negative
        return float(
            np.sum(positive * (negative_before + 0.5 * negative)) / denominator
        )

    def _calibration_slope(self, weights: np.ndarray) -> float:
        positive = float(np.dot(weights, self.targets))
        total = float(weights.sum())
        if total <= 0.0 or positive <= 0.0 or positive >= total:
            return float("nan")
        try:
            model = LogisticRegression(
                C=1e6,
                solver="lbfgs",
                max_iter=1000,
                fit_intercept=True,
            )
            model.fit(
                self.logits.reshape(-1, 1),
                self.targets.astype(int),
                sample_weight=weights,
            )
            return float(model.coef_[0, 0])
        except (ValueError, FloatingPointError):
            return float("nan")

    def evaluate(
        self, cluster_counts: np.ndarray, metrics: Iterable[str]
    ) -> dict[str, float]:
        counts = np.asarray(cluster_counts, dtype=float)
        if counts.size != self.n_clusters:
            raise ValueError("Cluster count vector has the wrong length")
        interaction_weights = counts[self.clusters]
        total = float(interaction_weights.sum())
        if total <= 0.0:
            raise ValueError("At least one cluster must have positive weight")
        requested = set(metrics)
        result: dict[str, float] = {}
        if "auc_global" in requested:
            # Reuse the prepared score ordering; no prediction sorting is needed
            # inside bootstrap replicates.
            sorted_weights = counts[self.auc_clusters]
            positive = np.add.reduceat(
                sorted_weights * self.auc_targets, self.auc_group_starts
            )
            negative = np.add.reduceat(
                sorted_weights * (1.0 - self.auc_targets),
                self.auc_group_starts,
            )
            denominator = positive.sum() * negative.sum()
            if denominator <= 0.0:
                result["auc_global"] = float("nan")
            else:
                negative_before = np.cumsum(negative) - negative
                result["auc_global"] = float(
                    np.sum(positive * (negative_before + 0.5 * negative))
                    / denominator
                )
        if "auc_macro" in requested:
            valid = np.isfinite(self.student_auc) & (counts > 0.0)
            result["auc_macro"] = (
                float(np.average(self.student_auc[valid], weights=counts[valid]))
                if valid.any()
                else float("nan")
            )
        if "log_loss" in requested:
            result["log_loss"] = float(
                np.dot(interaction_weights, self.log_loss_values) / total
            )
        if "brier" in requested:
            result["brier"] = float(
                np.dot(interaction_weights, self.brier_values) / total
            )
        if "ece" in requested:
            bin_weight = np.bincount(
                self.ece_bins,
                weights=interaction_weights,
                minlength=self.n_ece_bins,
            )
            probability_sum = np.bincount(
                self.ece_bins,
                weights=interaction_weights * self.probs,
                minlength=self.n_ece_bins,
            )
            target_sum = np.bincount(
                self.ece_bins,
                weights=interaction_weights * self.targets,
                minlength=self.n_ece_bins,
            )
            occupied = bin_weight > 0.0
            result["ece"] = float(
                np.sum(
                    bin_weight[occupied]
                    / total
                    * np.abs(
                        probability_sum[occupied] / bin_weight[occupied]
                        - target_sum[occupied] / bin_weight[occupied]
                    )
                )
            )
        if "calibration_slope_error" in requested:
            slope = self._calibration_slope(interaction_weights)
            result["calibration_slope_error"] = abs(slope - 1.0)
        return result


def _stratified_cluster_counts(
    fold_clusters: Mapping[int, np.ndarray], n_clusters: int, rng: np.random.Generator
) -> np.ndarray:
    counts = np.zeros(n_clusters, dtype=np.int64)
    for clusters in fold_clusters.values():
        if clusters.size == 0:
            continue
        sampled = rng.integers(0, clusters.size, size=clusters.size)
        counts[clusters] = np.bincount(sampled, minlength=clusters.size)
    return counts


def analyse_predictive_comparison(
    *,
    dataset: str,
    ablation_batch: str | Path,
    comparison: Mapping[str, Any],
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    candidate = str(comparison["candidate"])
    reference = str(comparison["reference"])
    comparison_id = str(comparison["id"])
    metric_specs = list(comparison["metrics"])
    metric_names = [str(spec["name"]) for spec in metric_specs]
    paired = load_paired_predictions(ablation_batch, candidate, reference)
    candidate_metrics = PreparedPredictionMetrics(
        paired.targets,
        paired.candidate_probs,
        paired.interaction_cluster,
        paired.n_clusters,
    )
    reference_metrics = PreparedPredictionMetrics(
        paired.targets,
        paired.reference_probs,
        paired.interaction_cluster,
        paired.n_clusters,
    )
    observed_counts = np.ones(paired.n_clusters, dtype=np.int64)
    candidate_observed = candidate_metrics.evaluate(observed_counts, metric_names)
    reference_observed = reference_metrics.evaluate(observed_counts, metric_names)

    rng = np.random.default_rng(seed)
    distributions = {
        metric: np.full(n_bootstrap, np.nan, dtype=float) for metric in metric_names
    }
    for replicate in range(n_bootstrap):
        counts = _stratified_cluster_counts(
            paired.fold_clusters, paired.n_clusters, rng
        )
        candidate_values = candidate_metrics.evaluate(counts, metric_names)
        reference_values = reference_metrics.evaluate(counts, metric_names)
        for metric in metric_names:
            distributions[metric][replicate] = (
                candidate_values[metric] - reference_values[metric]
            )

    rows: list[dict[str, Any]] = []
    noninferiority: list[dict[str, Any]] = []
    named_distributions: dict[str, np.ndarray] = {}
    for spec in metric_specs:
        metric = str(spec["name"])
        row = summarise_paired_distribution(
            section="predictive",
            dataset=dataset,
            comparison_id=comparison_id,
            candidate=candidate,
            reference=reference,
            metric=metric,
            candidate_estimate=candidate_observed[metric],
            reference_estimate=reference_observed[metric],
            bootstrap_differences=distributions[metric],
            direction=str(spec["direction"]),
            family=str(spec["family"]),
            scope=str(spec.get("scope", "secondary")),
            sampling_unit="student_cluster_stratified_by_fold",
            n_units=paired.n_clusters,
            confidence=confidence,
        )
        rows.append(row)
        noninferiority.extend(
            noninferiority_rows(row, spec.get("noninferiority_margins", []))
        )
        named_distributions[f"{dataset}__{comparison_id}__{metric}"] = distributions[
            metric
        ]
    return rows, noninferiority, named_distributions
