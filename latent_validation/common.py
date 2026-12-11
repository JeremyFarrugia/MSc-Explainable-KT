"""Shared data, metric, and artifact helpers for latent validation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence as TypingSequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
)


EPS = 1e-7


@dataclass(frozen=True)
class StudentSequence:
    """One tail-truncated, chronologically ordered student history."""

    student_id: int
    q_ids: np.ndarray
    responses: np.ndarray


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=json_default, allow_nan=False)


def finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def load_sequences(
    processed_dir: str | Path,
    max_seq_len: int,
    min_seq_len: int,
) -> dict[int, StudentSequence]:
    """Load sequences using the same tail truncation as the neural pipeline."""

    logs = pd.read_csv(
        Path(processed_dir) / "student_logs.csv",
        usecols=["student_id", "question_id", "order_id", "correct"],
    )
    logs = logs.sort_values(["student_id", "order_id"])
    sequences: dict[int, StudentSequence] = {}
    for sid, group in logs.groupby("student_id", sort=False):
        if len(group) < min_seq_len:
            continue
        group = group.iloc[-max_seq_len:]
        sequences[int(sid)] = StudentSequence(
            student_id=int(sid),
            q_ids=group["question_id"].to_numpy(dtype=np.int64),
            responses=group["correct"].to_numpy(dtype=np.float32),
        )
    return sequences


def load_question_kcs(
    processed_dir: str | Path,
) -> tuple[dict[int, np.ndarray], pd.DataFrame, pd.DataFrame]:
    """Return the item-to-KC mapping and the source item/KC tables."""

    processed_dir = Path(processed_dir)
    questions = pd.read_csv(processed_dir / "questions.csv")
    kcs = pd.read_csv(processed_dir / "kcs.csv")
    mapping: dict[int, np.ndarray] = {}
    for row in questions.itertuples(index=False):
        raw = "" if pd.isna(row.kc_ids) else str(row.kc_ids)
        values = [int(value) for value in raw.split("|") if value != ""]
        mapping[int(row.question_id)] = np.asarray(sorted(set(values)), dtype=np.int64)
    return mapping, questions, kcs


def selected_sequences(
    sequences: dict[int, StudentSequence],
    student_ids: Iterable[int],
) -> list[StudentSequence]:
    return [sequences[int(sid)] for sid in student_ids if int(sid) in sequences]


def safe_auc(targets: TypingSequence[float], probs: TypingSequence[float]) -> float | None:
    y = np.asarray(targets, dtype=float)
    p = np.asarray(probs, dtype=float)
    if y.size == 0 or np.unique(y).size < 2:
        return None
    return float(roc_auc_score(y, p))


def expected_calibration_error(
    targets: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> float | None:
    if targets.size == 0:
        return None
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Probability 1 belongs in the final bin.
    bins = np.minimum(np.digitize(probs, edges[1:-1], right=False), n_bins - 1)
    total = float(targets.size)
    result = 0.0
    for bin_id in range(n_bins):
        mask = bins == bin_id
        if not mask.any():
            continue
        result += float(mask.sum()) / total * abs(
            float(probs[mask].mean()) - float(targets[mask].mean())
        )
    return float(result)


def calibration_intercept_slope(
    targets: np.ndarray,
    probs: np.ndarray,
) -> tuple[float | None, float | None]:
    """Fit observed outcome ~ intercept + slope * prediction logit."""

    if targets.size == 0 or np.unique(targets).size < 2:
        return None, None
    clipped = np.clip(probs, 1e-5, 1.0 - 1e-5)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    try:
        model = LogisticRegression(
            C=1e6,
            solver="lbfgs",
            max_iter=1000,
            fit_intercept=True,
        )
        model.fit(logits, targets.astype(int))
        return float(model.intercept_[0]), float(model.coef_[0, 0])
    except (ValueError, FloatingPointError):
        return None, None


def binary_metrics(
    targets: TypingSequence[float],
    probs: TypingSequence[float],
    student_slices: TypingSequence[slice] | None = None,
    threshold: float = 0.5,
    ece_bins: int = 10,
) -> dict[str, Any]:
    """Return discrimination, proper-score, classification and calibration metrics."""

    y = np.asarray(targets, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), EPS, 1.0 - EPS)
    if y.size != p.size:
        raise ValueError("targets and probs must have equal length")
    pred = (p >= threshold).astype(int)
    macro_aucs: list[float] = []
    if student_slices is not None:
        for student_slice in student_slices:
            auc = safe_auc(y[student_slice], p[student_slice])
            if auc is not None:
                macro_aucs.append(auc)
    cal_intercept, cal_slope = calibration_intercept_slope(y, p)
    return {
        "auc_global": safe_auc(y, p),
        "auc_macro": float(np.mean(macro_aucs)) if macro_aucs else None,
        "log_loss": (
            float(np.mean(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))
            if y.size
            else None
        ),
        # Retained as a compatibility alias for historical IRT artifacts.
        "loss": (
            float(np.mean(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))
            if y.size
            else None
        ),
        "brier": float(np.mean((p - y) ** 2)) if y.size else None,
        "accuracy": float(accuracy_score(y, pred)) if y.size else None,
        "balanced_accuracy": (
            float(balanced_accuracy_score(y, pred)) if np.unique(y).size > 1 else None
        ),
        "mcc": float(matthews_corrcoef(y, pred)) if np.unique(y).size > 1 else None,
        "calibration_intercept": cal_intercept,
        "calibration_slope": cal_slope,
        "ece": expected_calibration_error(y, p, n_bins=ece_bins),
        "n_steps": int(y.size),
        "n_macro_students": int(len(macro_aucs)),
    }


def flatten_record_predictions(
    records: TypingSequence[dict[str, Any]],
    probability_field: str = "pred_response",
    target_field: str = "actual_response",
) -> tuple[np.ndarray, np.ndarray, list[slice]]:
    targets: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    slices: list[slice] = []
    cursor = 0
    for record in records:
        y = np.asarray(record[target_field], dtype=float).reshape(-1)
        p = np.asarray(record[probability_field], dtype=float).reshape(-1)
        n = min(y.size, p.size)
        if n == 0:
            continue
        targets.append(y[:n])
        probs.append(p[:n])
        slices.append(slice(cursor, cursor + n))
        cursor += n
    if not targets:
        return np.asarray([], dtype=float), np.asarray([], dtype=float), []
    return np.concatenate(targets), np.concatenate(probs), slices


def summarise_fold_metric(values: Iterable[float | None]) -> dict[str, Any] | None:
    clean = np.asarray(
        [float(value) for value in values if value is not None and np.isfinite(value)],
        dtype=float,
    )
    if clean.size == 0:
        return None
    if clean.size > 1:
        # Student/fold runs are few; the t multiplier is safer than 1.96.
        try:
            from scipy.stats import t as student_t

            multiplier = float(student_t.ppf(0.975, clean.size - 1))
        except Exception:
            multiplier = 1.96
        half_width = multiplier * float(clean.std(ddof=1)) / math.sqrt(clean.size)
    else:
        half_width = 0.0
    mean = float(clean.mean())
    return {
        "mean": mean,
        "std": float(clean.std(ddof=1)) if clean.size > 1 else 0.0,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
        "n_folds": int(clean.size),
        "values": clean.tolist(),
    }


def sanitise_for_json(value: Any) -> Any:
    """Recursively replace non-finite floats, which strict JSON cannot encode."""

    if isinstance(value, dict):
        return {str(k): sanitise_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitise_for_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return sanitise_for_json(value.tolist())
    if isinstance(value, np.generic):
        return sanitise_for_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value

