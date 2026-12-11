"""Paired variant-level inference for the Synthetic-5 benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .common import exact_sign_flip_pvalue, summarise_paired_distribution


def _paired_variant_analysis(
    *,
    frame: pd.DataFrame,
    section: str,
    comparison: Mapping[str, Any],
    metric_specs: list[Mapping[str, Any]],
    n_bootstrap: int,
    confidence: float,
    rng: np.random.Generator,
    distribution_prefix: str,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Analyse already-aggregated, matched Synthetic-5 variant estimates."""

    candidate = str(comparison["candidate"])
    reference = str(comparison["reference"])
    comparison_id = str(comparison["id"])
    candidate_frame = frame[frame["ablation_id"] == candidate]
    reference_frame = frame[frame["ablation_id"] == reference]
    rows: list[dict[str, Any]] = []
    distributions: dict[str, np.ndarray] = {}
    for spec in metric_specs:
        metric = str(spec["name"])
        if metric not in frame:
            raise ValueError(f"Synthetic-5 table does not contain {metric}")
        paired = candidate_frame[["variant", metric]].merge(
            reference_frame[["variant", metric]],
            on="variant",
            how="inner",
            suffixes=("_candidate", "_reference"),
        ).dropna()
        if paired.empty:
            raise ValueError(f"No matched variants for {comparison_id}/{metric}")
        candidate_values = paired[f"{metric}_candidate"].to_numpy(dtype=float)
        reference_values = paired[f"{metric}_reference"].to_numpy(dtype=float)
        unit_differences = candidate_values - reference_values
        bootstrap = np.full(n_bootstrap, np.nan, dtype=float)
        for replicate in range(n_bootstrap):
            selected = rng.integers(0, unit_differences.size, size=unit_differences.size)
            bootstrap[replicate] = float(unit_differences[selected].mean())
        row = summarise_paired_distribution(
            section=section,
            dataset="synthetic5",
            comparison_id=comparison_id,
            candidate=candidate,
            reference=reference,
            metric=metric,
            candidate_estimate=float(candidate_values.mean()),
            reference_estimate=float(reference_values.mean()),
            bootstrap_differences=bootstrap,
            direction=str(spec["direction"]),
            family=str(spec["family"]),
            scope=str(spec.get("scope", "confirmatory")),
            sampling_unit="matched_evaluation_variant",
            n_units=int(unit_differences.size),
            confidence=confidence,
            p_value=exact_sign_flip_pvalue(unit_differences),
            p_method="exact_paired_sign_flip",
        )
        rows.append(row)
        distributions[f"{distribution_prefix}__{comparison_id}__{metric}"] = bootstrap
    return rows, distributions


def analyse_synthetic_comparisons(
    *,
    run_dir: str | Path,
    comparisons: list[Mapping[str, Any]],
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    path = Path(run_dir) / "interpretability_recovery.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Synthetic-5 recovery table: {path}")
    frame = pd.read_csv(path)
    rows: list[dict[str, Any]] = []
    distributions: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(seed)
    for comparison in comparisons:
        comparison_rows, comparison_distributions = _paired_variant_analysis(
            frame=frame,
            section="synthetic5",
            comparison=comparison,
            metric_specs=list(comparison["metrics"]),
            n_bootstrap=n_bootstrap,
            confidence=confidence,
            rng=rng,
            distribution_prefix="synthetic5",
        )
        rows.extend(comparison_rows)
        distributions.update(comparison_distributions)
    return rows, distributions


def analyse_within_kc_comparisons(
    *,
    run_dir: str | Path,
    comparisons: list[Mapping[str, Any]],
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], pd.DataFrame]:
    """Compare within-KC recovery without treating individual KCs as replicates.

    Per-KC estimates are first macro-averaged within each dataset variant. The
    paired variant is then the inferential unit, matching the rest of the
    Synthetic-5 analysis. The returned descriptive table retains KC-level
    sample sizes, coverage, means, and dispersion.
    """

    path = Path(run_dir) / "within_kc_difficulty_recovery.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Synthetic-5 within-KC table: {path}")
    frame = pd.read_csv(path)
    required = {
        "ablation_id",
        "variant",
        "true_kc_id",
        "n_items",
        "difficulty_spearman",
        "difficulty_kendall",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Synthetic-5 within-KC table lacks columns: {missing}")

    descriptive = (
        frame.groupby(["ablation_id", "model", "true_kc_id"], dropna=False)
        .agg(
            n_variants=("variant", "nunique"),
            n_items_min=("n_items", "min"),
            n_items_max=("n_items", "max"),
            spearman_defined=("difficulty_spearman", "count"),
            difficulty_spearman_mean=("difficulty_spearman", "mean"),
            difficulty_spearman_sd=("difficulty_spearman", lambda x: x.std(ddof=0)),
            kendall_defined=("difficulty_kendall", "count"),
            difficulty_kendall_mean=("difficulty_kendall", "mean"),
            difficulty_kendall_sd=("difficulty_kendall", lambda x: x.std(ddof=0)),
        )
        .reset_index()
    )

    variant_macro = (
        frame.groupby(["ablation_id", "model", "variant"], dropna=False)
        .agg(
            difficulty_spearman=("difficulty_spearman", "mean"),
            difficulty_kendall=("difficulty_kendall", "mean"),
            difficulty_within_kc_defined_spearman=("difficulty_spearman", "count"),
            difficulty_within_kc_defined_kendall=("difficulty_kendall", "count"),
            difficulty_within_kc_total=("true_kc_id", "nunique"),
        )
        .reset_index()
    )
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    distributions: dict[str, np.ndarray] = {}
    for comparison in comparisons:
        comparison_rows, comparison_distributions = _paired_variant_analysis(
            frame=variant_macro,
            section="synthetic5_within_kc",
            comparison=comparison,
            metric_specs=list(comparison["metrics"]),
            n_bootstrap=n_bootstrap,
            confidence=confidence,
            rng=rng,
            distribution_prefix="synthetic5_within_kc",
        )
        rows.extend(comparison_rows)
        distributions.update(comparison_distributions)
    return rows, distributions, descriptive
