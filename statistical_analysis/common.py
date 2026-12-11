"""Shared inference and reporting helpers.

The project deliberately separates model fitting, descriptive validation, and
statistical inference.  Helpers in this module operate on paired estimates and
never treat interaction rows as independent when the configured sampling unit
is a student, item, KC, or Synthetic-5 variant.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    Path(path).write_text(
        json.dumps(sanitise_json(dict(payload)), indent=2),
        encoding="utf-8",
    )


def sanitise_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): sanitise_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitise_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return sanitise_json(value.tolist())
    if isinstance(value, np.generic):
        return sanitise_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def percentile_interval(
    values: Iterable[float], confidence: float = 0.95
) -> tuple[float, float]:
    clean = np.asarray(list(values), dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return float("nan"), float("nan")
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(clean, [alpha, 1.0 - alpha])
    return float(low), float(high)


def bootstrap_sign_pvalue(values: Iterable[float]) -> float | None:
    """Return a two-sided paired-bootstrap sign-tail probability.

    This accompanies a percentile interval; it is not presented as an exact
    randomisation p-value.  Exact paired sign-flip tests are used for the small
    Synthetic-5 variant sample instead.
    """

    clean = np.asarray(list(values), dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return None
    lower = (float(np.count_nonzero(clean <= 0.0)) + 1.0) / (clean.size + 1.0)
    upper = (float(np.count_nonzero(clean >= 0.0)) + 1.0) / (clean.size + 1.0)
    return float(min(1.0, 2.0 * min(lower, upper)))


def centered_bootstrap_pvalue(
    values: Iterable[float], observed_difference: float
) -> float | None:
    """Two-sided paired-bootstrap test after imposing the zero-difference null."""

    clean = np.asarray(list(values), dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return None
    null_distribution = clean - float(observed_difference)
    extreme = np.count_nonzero(
        np.abs(null_distribution) >= abs(float(observed_difference))
    )
    return float((extreme + 1.0) / (clean.size + 1.0))


def exact_sign_flip_pvalue(differences: Iterable[float]) -> float | None:
    """Exact two-sided paired sign-flip test for at most 20 matched units."""

    delta = np.asarray(list(differences), dtype=float)
    delta = delta[np.isfinite(delta)]
    n = int(delta.size)
    if n == 0:
        return None
    if n > 20:
        raise ValueError("Exact sign-flip enumeration is limited to 20 units")
    observed = abs(float(delta.mean()))
    assignments = np.arange(1 << n, dtype=np.uint64)[:, None]
    bits = np.arange(n, dtype=np.uint64)[None, :]
    signs = 1.0 - 2.0 * ((assignments >> bits) & 1).astype(float)
    permuted = np.abs((signs @ delta) / n)
    tolerance = np.finfo(float).eps * max(1.0, observed) * 16.0
    return float(np.mean(permuted >= observed - tolerance))


def summarise_paired_distribution(
    *,
    section: str,
    dataset: str,
    comparison_id: str,
    candidate: str,
    reference: str,
    metric: str,
    candidate_estimate: float,
    reference_estimate: float,
    bootstrap_differences: np.ndarray,
    direction: str,
    family: str,
    scope: str,
    sampling_unit: str,
    n_units: int,
    confidence: float,
    p_value: float | None = None,
    p_method: str = "paired_cluster_bootstrap_null_centered_two_sided",
) -> dict[str, Any]:
    if direction not in {"higher", "lower"}:
        raise ValueError("direction must be 'higher' or 'lower'")
    observed_difference = float(candidate_estimate - reference_estimate)
    multiplier = 1.0 if direction == "higher" else -1.0
    boot = np.asarray(bootstrap_differences, dtype=float)
    difference_low, difference_high = percentile_interval(boot, confidence)
    improvements = multiplier * boot
    improvement_low, improvement_high = percentile_interval(improvements, confidence)
    if p_value is None:
        p_value = centered_bootstrap_pvalue(boot, observed_difference)
    return {
        "section": section,
        "dataset": dataset,
        "comparison_id": comparison_id,
        "candidate": candidate,
        "reference": reference,
        "metric": metric,
        "direction": direction,
        "family": family,
        "scope": scope,
        "sampling_unit": sampling_unit,
        "n_units": int(n_units),
        "candidate_estimate": float(candidate_estimate),
        "reference_estimate": float(reference_estimate),
        "difference": observed_difference,
        "difference_ci_low": difference_low,
        "difference_ci_high": difference_high,
        "improvement": multiplier * observed_difference,
        "improvement_ci_low": improvement_low,
        "improvement_ci_high": improvement_high,
        "confidence_level": float(confidence),
        "p_value": p_value,
        "p_value_method": p_method,
    }


def adjust_holm(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply Holm's step-down correction independently within each family."""

    result = frame.copy()
    result["p_value_holm"] = np.nan
    result["holm_family_size"] = 0
    if result.empty or "family" not in result:
        return result
    for family, indices in result.groupby("family", sort=False).groups.items():
        valid = [
            index
            for index in indices
            if pd.notna(result.at[index, "p_value"])
            and np.isfinite(float(result.at[index, "p_value"]))
        ]
        result.loc[list(indices), "holm_family_size"] = len(valid)
        if not valid:
            continue
        ordered = sorted(valid, key=lambda index: float(result.at[index, "p_value"]))
        m = len(ordered)
        running = 0.0
        for rank, index in enumerate(ordered):
            adjusted = min(1.0, (m - rank) * float(result.at[index, "p_value"]))
            running = max(running, adjusted)
            result.at[index, "p_value_holm"] = running
    return result


def noninferiority_rows(
    result: Mapping[str, Any], margins: Iterable[float]
) -> list[dict[str, Any]]:
    """Evaluate sensitivity margins on the oriented improvement scale."""

    rows = []
    lower = float(result["improvement_ci_low"])
    for margin in margins:
        margin = float(margin)
        if margin < 0.0:
            raise ValueError("Non-inferiority margins must be non-negative")
        rows.append(
            {
                "dataset": result["dataset"],
                "comparison_id": result["comparison_id"],
                "metric": result["metric"],
                "direction": result["direction"],
                "margin": margin,
                "improvement": result["improvement"],
                "improvement_ci_low": lower,
                "noninferior": bool(lower > -margin),
                "interpretation": (
                    "sensitivity analysis; margin was not preregistered"
                ),
            }
        )
    return rows
