#!/usr/bin/env python
"""Fit canonical LFA and PFA baselines on the P-XKT student folds.

The implementation keeps the reference-model estimands explicit:

* LFA/PFA ``kc_easiness`` values are KC intercepts, not item difficulty.
* ``kc_difficulty`` is the sign-reversed KC intercept.
* item values are exported only as labelled tag-set proxies.
* all opportunity, success, and failure features exclude the current response.
* held-out predictions are causal; an optional LFA student offset is updated
  only after the current prediction has been recorded.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from dataset_support import DATASET_CHOICES, resolve_artifact_dataset, resolve_dataset_paths
from latent_validation.common import (
    EPS,
    StudentSequence,
    binary_metrics,
    flatten_record_predictions,
    load_question_kcs,
    load_sequences,
    read_json,
    sanitise_for_json,
    selected_sequences,
    summarise_fold_metric,
    write_json,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_BATCH = Path("outputs") / "cv" / "ablations" / "initial-ablations"
DEFAULT_OUTPUT_ROOT = Path("outputs") / "cv" / "learning_factor_baselines"
MODELS = ("LFA", "PFA")
ARTIFACT_VERSION = 1


@dataclass(frozen=True)
class FeatureLayout:
    model: str
    n_students: int
    num_kcs: int
    include_student_intercept: bool

    @property
    def student_start(self) -> int:
        return 0

    @property
    def baseline_start(self) -> int:
        return self.n_students if self.include_student_intercept else 0

    @property
    def learning_start(self) -> int:
        return self.baseline_start + self.num_kcs

    @property
    def failure_start(self) -> int | None:
        return self.learning_start + self.num_kcs if self.model == "PFA" else None

    @property
    def n_features(self) -> int:
        if self.model == "PFA":
            return self.learning_start + 2 * self.num_kcs
        return self.learning_start + self.num_kcs


@dataclass
class LearningFactorState:
    model: str
    intercept: float
    kc_easiness: np.ndarray
    success_or_opportunity: np.ndarray
    failure: np.ndarray | None
    train_student_ids: np.ndarray
    train_student_intercepts: np.ndarray | None
    multi_kc: str
    include_student_intercept: bool
    regularisation_c: float


def kc_weights(kcs: np.ndarray, convention: str) -> np.ndarray:
    if kcs.size == 0:
        return np.asarray([], dtype=np.float64)
    if convention == "mean":
        return np.full(kcs.size, 1.0 / kcs.size, dtype=np.float64)
    if convention == "sum":
        return np.ones(kcs.size, dtype=np.float64)
    raise ValueError(f"Unknown multi-KC convention: {convention}")


def _append_features(
    rows: list[int],
    cols: list[int],
    values: list[float],
    row_id: int,
    indices: np.ndarray,
    feature_values: np.ndarray,
) -> None:
    valid = np.isfinite(feature_values) & (feature_values != 0.0)
    if not valid.any():
        return
    rows.extend([row_id] * int(valid.sum()))
    cols.extend(indices[valid].astype(int).tolist())
    values.extend(feature_values[valid].astype(float).tolist())


def build_design(
    sequences: list[StudentSequence],
    question_kcs: dict[int, np.ndarray],
    layout: FeatureLayout,
    student_to_index: dict[int, int],
    multi_kc: str,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Build a sparse causal design matrix for canonical LFA/PFA."""

    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    targets: list[float] = []
    row_id = 0
    for sequence in sequences:
        opportunities = np.zeros(layout.num_kcs, dtype=np.float64)
        successes = np.zeros(layout.num_kcs, dtype=np.float64)
        failures = np.zeros(layout.num_kcs, dtype=np.float64)
        for qid, response in zip(sequence.q_ids, sequence.responses):
            if layout.include_student_intercept and sequence.student_id in student_to_index:
                rows.append(row_id)
                cols.append(layout.student_start + student_to_index[sequence.student_id])
                values.append(1.0)

            kcs = question_kcs.get(int(qid), np.asarray([], dtype=np.int64))
            weights = kc_weights(kcs, multi_kc)
            if kcs.size:
                _append_features(
                    rows,
                    cols,
                    values,
                    row_id,
                    layout.baseline_start + kcs,
                    weights,
                )
                if layout.model == "LFA":
                    _append_features(
                        rows,
                        cols,
                        values,
                        row_id,
                        layout.learning_start + kcs,
                        weights * opportunities[kcs],
                    )
                else:
                    _append_features(
                        rows,
                        cols,
                        values,
                        row_id,
                        layout.learning_start + kcs,
                        weights * successes[kcs],
                    )
                    assert layout.failure_start is not None
                    _append_features(
                        rows,
                        cols,
                        values,
                        row_id,
                        layout.failure_start + kcs,
                        weights * failures[kcs],
                    )

            targets.append(float(response))
            if kcs.size:
                opportunities[kcs] += 1.0
                if float(response) >= 0.5:
                    successes[kcs] += 1.0
                else:
                    failures[kcs] += 1.0
            row_id += 1

    design = sparse.coo_matrix(
        (values, (rows, cols)),
        shape=(row_id, layout.n_features),
        dtype=np.float64,
    ).tocsr()
    return design, np.asarray(targets, dtype=np.float64)


def unpack_model(
    estimator: LogisticRegression,
    layout: FeatureLayout,
    train_student_ids: list[int],
    multi_kc: str,
    regularisation_c: float,
) -> LearningFactorState:
    coefficients = estimator.coef_.reshape(-1).astype(np.float64)
    intercept = float(estimator.intercept_[0])
    student_values: np.ndarray | None = None
    if layout.include_student_intercept:
        student_values = coefficients[: layout.n_students].copy()
        # Resolve the arbitrary global/student offset while preserving logits.
        student_mean = float(student_values.mean()) if student_values.size else 0.0
        student_values -= student_mean
        intercept += student_mean
    kc_easiness = coefficients[
        layout.baseline_start : layout.baseline_start + layout.num_kcs
    ].copy()
    learning = coefficients[
        layout.learning_start : layout.learning_start + layout.num_kcs
    ].copy()
    failure = None
    if layout.model == "PFA":
        assert layout.failure_start is not None
        failure = coefficients[
            layout.failure_start : layout.failure_start + layout.num_kcs
        ].copy()
    return LearningFactorState(
        model=layout.model,
        intercept=intercept,
        kc_easiness=kc_easiness,
        success_or_opportunity=learning,
        failure=failure,
        train_student_ids=np.asarray(train_student_ids, dtype=np.int64),
        train_student_intercepts=student_values,
        multi_kc=multi_kc,
        include_student_intercept=layout.include_student_intercept,
        regularisation_c=float(regularisation_c),
    )


def base_and_learning_logit(
    state: LearningFactorState,
    kcs: np.ndarray,
    opportunities: np.ndarray,
    successes: np.ndarray,
    failures: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    weights = kc_weights(kcs, state.multi_kc)
    if not kcs.size:
        return float(state.intercept), 0.0, np.asarray([], dtype=np.float64)
    kc_base = weights * state.kc_easiness[kcs]
    if state.model == "LFA":
        kc_learning = weights * state.success_or_opportunity[kcs] * opportunities[kcs]
    else:
        assert state.failure is not None
        kc_learning = weights * (
            state.success_or_opportunity[kcs] * successes[kcs]
            + state.failure[kcs] * failures[kcs]
        )
    return (
        float(state.intercept + kc_base.sum()),
        float(kc_learning.sum()),
        kc_base + kc_learning,
    )


def fit_posthoc_student_offset(
    fixed_logits: np.ndarray,
    targets: np.ndarray,
    regularisation: float,
    steps: int,
) -> float:
    """Fit a labelled post-hoc scalar without using it for causal metrics."""

    theta = 0.0
    for _ in range(steps):
        logits = np.clip(fixed_logits + theta, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        gradient = float(np.mean(probs - targets) + regularisation * theta)
        curvature = float(np.mean(probs * (1.0 - probs)) + regularisation)
        theta -= gradient / max(curvature, 1e-6)
    return float(theta)


def evaluate_sequences(
    state: LearningFactorState,
    sequences: list[StudentSequence],
    question_kcs: dict[int, np.ndarray],
    num_kcs: int,
    train_item_counts: np.ndarray,
    online_student_lr: float,
    online_student_reg: float,
    posthoc_steps: int,
    store_records: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    cold_steps = 0
    all_targets: list[float] = []
    all_probs: list[float] = []
    slices: list[slice] = []
    cursor = 0

    for sequence in sequences:
        opportunities = np.zeros(num_kcs, dtype=np.float64)
        successes = np.zeros(num_kcs, dtype=np.float64)
        failures = np.zeros(num_kcs, dtype=np.float64)
        student_offset = 0.0
        probs: list[float] = []
        base_logits: list[float] = []
        learning_logits: list[float] = []
        student_offsets: list[float] = []
        fixed_logits: list[float] = []
        kc_states: list[np.ndarray] = []

        for qid, response in zip(sequence.q_ids, sequence.responses):
            kcs = question_kcs.get(int(qid), np.asarray([], dtype=np.int64))
            base, learning, active_state = base_and_learning_logit(
                state, kcs, opportunities, successes, failures
            )
            fixed = base + learning
            logit = float(np.clip(fixed + student_offset, -30.0, 30.0))
            probability = float(1.0 / (1.0 + math.exp(-logit)))
            probs.append(probability)
            base_logits.append(base)
            learning_logits.append(learning)
            student_offsets.append(student_offset)
            fixed_logits.append(fixed)
            cold_steps += int(train_item_counts[int(qid)] <= 0)

            if store_records:
                kc_row = np.full(num_kcs, np.nan, dtype=np.float32)
                if kcs.size:
                    kc_row[kcs] = active_state.astype(np.float32)
                kc_states.append(kc_row)

            # New-student proficiency is updated only after predicting y_t.
            if state.include_student_intercept:
                gradient = probability - float(response) + online_student_reg * student_offset
                student_offset -= online_student_lr * gradient

            if kcs.size:
                opportunities[kcs] += 1.0
                if float(response) >= 0.5:
                    successes[kcs] += 1.0
                else:
                    failures[kcs] += 1.0

        targets = sequence.responses.astype(np.float64)
        all_targets.extend(targets.tolist())
        all_probs.extend(probs)
        slices.append(slice(cursor, cursor + len(targets)))
        cursor += len(targets)

        if store_records:
            posthoc = (
                fit_posthoc_student_offset(
                    np.asarray(fixed_logits),
                    targets,
                    online_student_reg,
                    posthoc_steps,
                )
                if state.include_student_intercept and posthoc_steps > 0
                else 0.0
            )
            records.append(
                {
                    "student_id": int(sequence.student_id),
                    "seq_len": int(len(targets)),
                    "q_ids": sequence.q_ids.astype(np.int64),
                    "actual_response": targets.astype(np.float32),
                    "pred_response": np.asarray(probs, dtype=np.float32),
                    "baseline_logit": np.asarray(base_logits, dtype=np.float32),
                    "learning_logit": np.asarray(learning_logits, dtype=np.float32),
                    "student_proficiency": np.asarray(student_offsets, dtype=np.float32),
                    "effective_logit": (
                        np.asarray(fixed_logits, dtype=np.float32)
                        + np.asarray(student_offsets, dtype=np.float32)
                    ),
                    "kc_state": np.stack(kc_states) if kc_states else np.empty((0, num_kcs)),
                    "student_proficiency_posthoc": float(posthoc),
                    "posthoc_used_for_prediction": False,
                }
            )

    metrics = binary_metrics(all_targets, all_probs, slices)
    metrics.update(
        {
            "cold_item_steps": int(cold_steps),
            "cold_item_rate": (
                float(cold_steps / len(all_targets)) if all_targets else None
            ),
            "causal_metrics": True,
            "posthoc_used_for_metrics": False,
        }
    )
    return metrics, records


def train_item_analysis(
    train_sequences: list[StudentSequence],
    num_questions: int,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    q_parts = [sequence.q_ids for sequence in train_sequences]
    y_parts = [sequence.responses for sequence in train_sequences]
    q_ids = np.concatenate(q_parts)
    responses = np.concatenate(y_parts).astype(float)
    counts = np.bincount(q_ids, minlength=num_questions).astype(np.int64)
    correct = np.bincount(q_ids, weights=responses, minlength=num_questions)
    global_rate = float(responses.mean())
    smoothed = (correct + 2.0 * global_rate) / (counts + 2.0)
    clipped = np.clip(smoothed, 1e-5, 1.0 - 1e-5)
    difficulty = -np.log(clipped / (1.0 - clipped))
    return (
        pd.DataFrame(
            {
                "question_id": np.arange(num_questions, dtype=int),
                "train_count": counts,
                "train_correct": correct,
                "correct_rate_smoothed": smoothed,
                "difficulty": difficulty,
                "estimation_split": "inner_train_only",
            }
        ),
        counts,
        global_rate,
    )


def save_kc_params(
    path: Path,
    state: LearningFactorState,
    kcs: pd.DataFrame,
    train_kc_counts: np.ndarray,
) -> None:
    frame = kcs[["kc_id", "kc_name"]].copy()
    ids = frame["kc_id"].to_numpy(dtype=int)
    frame["kc_easiness"] = state.kc_easiness[ids]
    frame["kc_difficulty"] = -state.kc_easiness[ids]
    if state.model == "LFA":
        frame["opportunity_slope"] = state.success_or_opportunity[ids]
    else:
        frame["success_slope"] = state.success_or_opportunity[ids]
        assert state.failure is not None
        frame["failure_slope"] = state.failure[ids]
    frame["train_opportunities"] = train_kc_counts[ids]
    frame.to_csv(path, index=False)


def save_item_proxies(
    path: Path,
    state: LearningFactorState,
    question_kcs: dict[int, np.ndarray],
    train_item_counts: np.ndarray,
) -> None:
    rows = []
    for qid in range(len(train_item_counts)):
        kcs = question_kcs.get(qid, np.asarray([], dtype=np.int64))
        easiness_sum = float(state.kc_easiness[kcs].sum()) if kcs.size else 0.0
        easiness_mean = float(state.kc_easiness[kcs].mean()) if kcs.size else 0.0
        selected = easiness_mean if state.multi_kc == "mean" else easiness_sum
        rows.append(
            {
                "question_id": qid,
                "kc_ids": "|".join(str(int(kc)) for kc in kcs),
                "tag_count": int(kcs.size),
                "tag_set_easiness_selected": selected,
                "tag_set_difficulty_selected": -selected,
                "tag_set_easiness_mean": easiness_mean,
                "tag_set_difficulty_mean": -easiness_mean,
                "tag_set_easiness_sum": easiness_sum,
                "tag_set_difficulty_sum": -easiness_sum,
                "train_count": int(train_item_counts[qid]),
                "is_item_parameter": False,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def training_kc_counts(
    sequences: Iterable[StudentSequence],
    question_kcs: dict[int, np.ndarray],
    num_kcs: int,
) -> np.ndarray:
    result = np.zeros(num_kcs, dtype=np.int64)
    for sequence in sequences:
        for qid in sequence.q_ids:
            kcs = question_kcs.get(int(qid), np.asarray([], dtype=np.int64))
            result[kcs] += 1
    return result


def parse_float_grid(raw: str) -> list[float]:
    values = [float(value.strip()) for value in raw.split(",") if value.strip()]
    if not values or any(value <= 0.0 for value in values):
        raise argparse.ArgumentTypeError("C grid must contain positive comma-separated values")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--ablation-batch", type=Path, default=DEFAULT_BATCH)
    parser.add_argument("--dataset", choices=DATASET_CHOICES, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--anchor-model", default="A1_exkt_full")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--multi-kc", choices=["mean", "sum"], default="mean")
    parser.add_argument(
        "--pfa-student-intercept",
        action="store_true",
        help="Non-canonical sensitivity option; canonical PFA omits it.",
    )
    parser.add_argument("--c-grid", type=parse_float_grid, default=[0.1, 1.0, 10.0])
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=200)
    parser.add_argument("--min-seq-len", type=int, default=10)
    parser.add_argument("--online-student-lr", type=float, default=0.2)
    parser.add_argument("--online-student-reg", type=float, default=1e-3)
    parser.add_argument("--posthoc-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata_path = args.ablation_batch / "batch_metadata.json"
    if not metadata_path.exists():
        metadata_path = args.ablation_batch / args.anchor_model / "run_metadata.json"
    source_metadata = read_json(metadata_path) if metadata_path.exists() else {}
    args.dataset = resolve_artifact_dataset(
        source_metadata, args.dataset, str(args.ablation_batch)
    )
    paths = resolve_dataset_paths(args.dataset, ROOT, processed_dir=args.processed_dir)
    args.processed_dir = paths.processed_dir
    tag = args.tag or "learning_factors_" + datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir = args.output_root / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    anchor_summary = read_json(
        args.ablation_batch / args.anchor_model / "summary_metrics.json"
    )
    fold_ids = [int(value) for value in anchor_summary.get("fold_ids", [])]
    if args.max_folds is not None:
        fold_ids = fold_ids[: args.max_folds]
    if not fold_ids:
        raise SystemExit("No folds selected.")

    sequences = load_sequences(
        args.processed_dir, args.max_seq_len, args.min_seq_len
    )
    question_kcs, questions, kcs = load_question_kcs(args.processed_dir)
    num_questions = int(questions["question_id"].max()) + 1
    num_kcs = int(kcs["kc_id"].max()) + 1
    metadata = {
        "artifact_version": ARTIFACT_VERSION,
        "dataset": args.dataset,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "tag": tag,
        "ablation_batch": str(args.ablation_batch),
        "anchor_model": args.anchor_model,
        "fold_ids": fold_ids,
        "models": args.models,
        "estimands": {
            "kc_easiness": "canonical KC intercept",
            "kc_difficulty": "negative canonical KC intercept",
            "item_proxy": "derived expert-tag-set aggregation; not an item parameter",
            "student_proficiency_posthoc": "construct comparison only; never predictive",
        },
        "causal_features": True,
        "multi_kc": args.multi_kc,
    }
    write_json(run_dir / "run_metadata.json", sanitise_for_json(metadata))
    write_json(
        run_dir / "config_snapshot.json",
        sanitise_for_json({**vars(args), "c_grid": args.c_grid}),
    )

    model_folds: dict[str, list[dict[str, Any]]] = {
        model: [] for model in args.models
    }
    for fold_id in fold_ids:
        split = read_json(
            args.ablation_batch
            / args.anchor_model
            / "folds"
            / f"fold_{fold_id}"
            / "student_split.json"
        )
        train_ids = [int(value) for value in split["inner_train_ids"]]
        val_ids = [int(value) for value in split["inner_val_ids"]]
        test_ids = [int(value) for value in split["test_ids"]]
        train_sequences = selected_sequences(sequences, train_ids)
        val_sequences = selected_sequences(sequences, val_ids)
        test_sequences = selected_sequences(sequences, test_ids)
        item_analysis, item_counts, global_rate = train_item_analysis(
            train_sequences, num_questions
        )
        kc_counts = training_kc_counts(train_sequences, question_kcs, num_kcs)

        print(
            f"Fold {fold_id}: {len(train_sequences)} train / "
            f"{len(val_sequences)} val / {len(test_sequences)} test students"
        )
        for model_name in args.models:
            model_dir = run_dir / "folds" / f"fold_{fold_id}" / model_name
            metrics_path = model_dir / "fold_metrics.json"
            if metrics_path.exists() and (model_dir / "diagnostics.pkl").exists():
                existing = read_json(metrics_path)
                if existing.get("artifact_version") == ARTIFACT_VERSION:
                    model_folds[model_name].append(existing)
                    print(f"  {model_name}: compatible artifacts found, skipping")
                    continue
            model_dir.mkdir(parents=True, exist_ok=True)
            include_student = model_name == "LFA" or args.pfa_student_intercept
            student_to_index = {
                sid: index for index, sid in enumerate(
                    [sequence.student_id for sequence in train_sequences]
                )
            }
            layout = FeatureLayout(
                model=model_name,
                n_students=len(student_to_index),
                num_kcs=num_kcs,
                include_student_intercept=include_student,
            )
            train_x, train_y = build_design(
                train_sequences,
                question_kcs,
                layout,
                student_to_index,
                args.multi_kc,
            )

            candidates: list[dict[str, Any]] = []
            best: tuple[float, LearningFactorState, LogisticRegression] | None = None
            for c_value in args.c_grid:
                estimator = LogisticRegression(
                    C=float(c_value),
                    penalty="l2",
                    solver="lbfgs",
                    max_iter=args.max_iter,
                    fit_intercept=True,
                    random_state=args.seed + fold_id,
                )
                estimator.fit(train_x, train_y.astype(int))
                converged = bool(
                    np.asarray(estimator.n_iter_).max() < args.max_iter
                )
                state = unpack_model(
                    estimator,
                    layout,
                    [sequence.student_id for sequence in train_sequences],
                    args.multi_kc,
                    c_value,
                )
                val_metrics, _ = evaluate_sequences(
                    state,
                    val_sequences,
                    question_kcs,
                    num_kcs,
                    item_counts,
                    args.online_student_lr,
                    args.online_student_reg,
                    posthoc_steps=0,
                    store_records=False,
                )
                val_loss = val_metrics["log_loss"]
                candidates.append(
                    {
                        "C": c_value,
                        "validation": val_metrics,
                        "solver_iterations": int(np.asarray(estimator.n_iter_).max()),
                        "converged": converged,
                    }
                )
                if val_loss is not None and (best is None or val_loss < best[0]):
                    best = (float(val_loss), state, estimator)
            if best is None:
                raise RuntimeError(f"{model_name} produced no finite validation loss")
            _, best_state, best_estimator = best
            metrics, records = evaluate_sequences(
                best_state,
                test_sequences,
                question_kcs,
                num_kcs,
                item_counts,
                args.online_student_lr,
                args.online_student_reg,
                args.posthoc_steps,
                store_records=True,
            )
            metrics.update(
                {
                    "artifact_version": ARTIFACT_VERSION,
                    "model": model_name,
                    "fold_id": fold_id,
                    "selected_C": best_state.regularisation_c,
                    "solver_iterations": int(
                        np.asarray(best_estimator.n_iter_).max()
                    ),
                    "converged": bool(
                        np.asarray(best_estimator.n_iter_).max() < args.max_iter
                    ),
                    "selection_metric": "causal validation log_loss",
                    "n_train_students": len(train_sequences),
                    "n_val_students": len(val_sequences),
                    "n_test_students": len(test_sequences),
                    "global_train_correct_rate": global_rate,
                    "multi_kc": args.multi_kc,
                    "include_student_intercept": include_student,
                    "canonical_pfa": bool(
                        model_name != "PFA" or not args.pfa_student_intercept
                    ),
                }
            )
            with (model_dir / "model.pkl").open("wb") as fh:
                pickle.dump(
                    {
                        "state": best_state,
                        "estimator": best_estimator,
                        "layout": layout,
                    },
                    fh,
                )
            with (model_dir / "diagnostics.pkl").open("wb") as fh:
                pickle.dump(
                    {
                        "artifact_version": ARTIFACT_VERSION,
                        "model": model_name,
                        "num_kcs": num_kcs,
                        "records": records,
                    },
                    fh,
                )
            write_json(
                model_dir / "selection_history.json",
                sanitise_for_json(candidates),
            )
            write_json(metrics_path, sanitise_for_json(metrics))
            item_analysis.to_csv(model_dir / "item_analysis.csv", index=False)
            save_kc_params(
                model_dir / "kc_params.csv", best_state, kcs, kc_counts
            )
            save_item_proxies(
                model_dir / "item_tag_set_proxies.csv",
                best_state,
                question_kcs,
                item_counts,
            )
            targets, probabilities, student_slices = flatten_record_predictions(records)
            diagnostic_metrics = binary_metrics(targets, probabilities, student_slices)
            write_json(
                model_dir / "diagnostics_summary.json",
                sanitise_for_json(
                    {
                        "model": model_name,
                        "n_students": len(records),
                        **diagnostic_metrics,
                    }
                ),
            )
            model_folds[model_name].append(metrics)
            print(
                f"  {model_name}: C={best_state.regularisation_c:g}, "
                f"AUC={metrics['auc_global']}, log-loss={metrics['log_loss']:.5f}"
            )

    metric_names = (
        "auc_global",
        "auc_macro",
        "log_loss",
        "brier",
        "accuracy",
        "balanced_accuracy",
        "mcc",
        "calibration_intercept",
        "calibration_slope",
        "ece",
        "cold_item_rate",
    )
    summary: dict[str, Any] = {
        "artifact_version": ARTIFACT_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "tag": tag,
        "fold_ids": fold_ids,
        "models": {},
    }
    comparison_rows = []
    for model_name, fold_metrics in model_folds.items():
        payload: dict[str, Any] = {
            "model": model_name,
            "fold_ids": [int(row["fold_id"]) for row in fold_metrics],
            "folds": fold_metrics,
        }
        for metric_name in metric_names:
            payload[metric_name] = summarise_fold_metric(
                row.get(metric_name) for row in fold_metrics
            )
            if payload[metric_name] is not None:
                comparison_rows.append(
                    {
                        "model": model_name,
                        "metric": metric_name,
                        **payload[metric_name],
                    }
                )
        summary["models"][model_name] = payload
    write_json(run_dir / "summary_metrics.json", sanitise_for_json(summary))
    pd.DataFrame(comparison_rows).to_csv(
        run_dir / "comparison_metrics.csv", index=False
    )
    print(f"Learning-factor baselines written to {run_dir}")


if __name__ == "__main__":
    main()
