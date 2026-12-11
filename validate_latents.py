#!/usr/bin/env python
"""Generate a construct-matched latent-validation report for P-XKT.

This command consumes existing held-out neural diagnostics plus artifacts from
``fit_irt_baselines.py`` and ``fit_learning_factor_baselines.py``.  It does not
refit any model and never pools fold parameters before calculating a fold
correlation.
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
import torch
from scipy.stats import kendalltau, pearsonr, spearmanr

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
    summarise_fold_metric,
    write_json,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_BATCH = Path("outputs") / "cv" / "ablations" / "initial-ablations"
DEFAULT_OUTPUT_ROOT = Path("outputs") / "cv" / "latent_validation"
IRT_MODELS = ("IRT_1PL", "IRT_2PL", "IRT_QMIRT")
LEARNING_MODELS = ("LFA", "PFA")


@dataclass
class RunContext:
    args: argparse.Namespace
    run_dir: Path
    processed_dir: Path
    question_kcs: dict[int, np.ndarray]
    questions: pd.DataFrame
    kcs: pd.DataFrame
    sequences: dict[int, StudentSequence]
    fold_ids: list[int]
    model_tag: str


def load_pickle(path: Path) -> Any:
    with path.open("rb") as fh:
        return pickle.load(fh)


def neural_fold_dir(ctx: RunContext, fold_id: int) -> Path:
    return (
        ctx.args.ablation_batch
        / ctx.model_tag
        / "folds"
        / f"fold_{fold_id}"
    )


def split_for_fold(ctx: RunContext, fold_id: int) -> dict[str, Any]:
    return read_json(neural_fold_dir(ctx, fold_id) / "student_split.json")


def load_neural_records(ctx: RunContext, fold_id: int) -> list[dict[str, Any]]:
    payload = load_pickle(neural_fold_dir(ctx, fold_id) / "diagnostics.pkl")
    records = payload["records"] if isinstance(payload, dict) else payload
    split = split_for_fold(ctx, fold_id)
    eligible_ids = sorted(
        int(sid)
        for sid in split["test_ids"]
        if int(sid) in ctx.sequences
    )
    if any("student_id" not in record for record in records):
        if len(records) != len(eligible_ids):
            raise ValueError(
                f"Fold {fold_id}: cannot recover legacy student IDs; "
                f"{len(records)} records != {len(eligible_ids)} eligible test IDs."
            )
        for record, student_id in zip(records, eligible_ids):
            record["student_id"] = student_id
            record["student_id_join"] = "recovered_from_sorted_fold_test_ids"
    else:
        for record in records:
            record["student_id_join"] = "explicit"
    return records


def finite_pairs(x: Iterable[float], y: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(list(x), dtype=float)
    ya = np.asarray(list(y), dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya)
    return xa[mask], ya[mask]


def correlation_row(
    x: Iterable[float],
    y: Iterable[float],
    **labels: Any,
) -> dict[str, Any]:
    xa, ya = finite_pairs(x, y)
    row = {**labels, "n": int(xa.size)}
    if xa.size < 3 or np.unique(xa).size < 2 or np.unique(ya).size < 2:
        return {**row, "pearson": None, "spearman": None, "kendall": None}
    return {
        **row,
        "pearson": float(pearsonr(xa, ya).statistic),
        "spearman": float(spearmanr(xa, ya).statistic),
        "kendall": float(kendalltau(xa, ya).statistic),
    }


def neural_item_stats(records: list[dict[str, Any]], fold_id: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in records:
        n = int(record["seq_len"])
        q_ids = np.asarray(record["q_ids"], dtype=int)[:n]
        difficulty = np.asarray(record["difficulty"], dtype=float)[:n]
        discrimination = np.asarray(
            record.get("item_disc", np.ones(n)), dtype=float
        )[:n]
        for qid, diff, disc in zip(q_ids, difficulty, discrimination):
            rows.append(
                {
                    "fold_id": fold_id,
                    "question_id": int(qid),
                    "conditional_difficulty": float(diff),
                    "conditional_discrimination": float(disc),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return (
        frame.groupby(["fold_id", "question_id"], as_index=False)
        .agg(
            conditional_difficulty_mean=("conditional_difficulty", "mean"),
            conditional_difficulty_median=("conditional_difficulty", "median"),
            conditional_difficulty_sd=("conditional_difficulty", "std"),
            conditional_difficulty_q05=(
                "conditional_difficulty",
                lambda values: float(np.quantile(values, 0.05)),
            ),
            conditional_difficulty_q95=(
                "conditional_difficulty",
                lambda values: float(np.quantile(values, 0.95)),
            ),
            conditional_discrimination_mean=(
                "conditional_discrimination",
                "mean",
            ),
            heldout_observations=("conditional_difficulty", "size"),
        )
        .fillna({"conditional_difficulty_sd": 0.0})
    )


@torch.no_grad()
def canonical_item_parameters(ctx: RunContext, fold_id: int) -> pd.DataFrame:
    """Evaluate item parameters at the fold model's learned initial memory.

    This is a fixed, student-independent reference state.  Item attributes are
    reconstructed using the original inner-train students so correctness and
    response-time attributes retain their training-only provenance.
    """

    from cv_tune import _instantiate_model, _load_family

    fold_dir = neural_fold_dir(ctx, fold_id)
    checkpoint_path = fold_dir / "checkpoint.pt"
    config_path = ctx.args.ablation_batch / ctx.model_tag / "resolved_model_config.json"
    metadata_path = ctx.args.ablation_batch / ctx.model_tag / "run_metadata.json"
    if not checkpoint_path.exists() or not config_path.exists():
        return pd.DataFrame()
    run_metadata = read_json(metadata_path)
    model_name = str(run_metadata.get("model", "e-xkt"))
    config = read_json(config_path)
    split = split_for_fold(ctx, fold_id)
    XKT, get_dataloaders = _load_family(model_name)
    loaders = get_dataloaders(
        processed_dir=ctx.processed_dir,
        pebg_path=None,
        dataset=ctx.args.dataset,
        max_seq_len=ctx.args.max_seq_len,
        min_seq_len=ctx.args.min_seq_len,
        batch_size=128,
        seed=int(run_metadata.get("seed", 42)) + fold_id,
        train_student_ids=[int(value) for value in split["inner_train_ids"]],
        val_student_ids=[int(value) for value in split["inner_val_ids"]],
        test_student_ids=[int(value) for value in split["test_ids"]],
    )
    train_loader, val_loader, test_loader, meta = loaders
    model = _instantiate_model(model_name, XKT, meta, config).to(torch.device("cpu"))
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()

    item_inputs: dict[int, tuple[int, np.ndarray, np.ndarray]] = {}
    for loader in (train_loader, val_loader, test_loader):
        for batch in loader:
            targets = batch["targets"]
            valid_positions = torch.nonzero(targets >= 0.0, as_tuple=False)
            for batch_index, step in valid_positions.tolist():
                qid = int(batch["q_ids"][batch_index, step].item())
                if qid in item_inputs:
                    continue
                item_inputs[qid] = (
                    int(batch["co_indices"][batch_index, step].item()),
                    batch["concept_dists"][batch_index, step].numpy().astype(np.float32),
                    batch["attrs"][batch_index, step].numpy().astype(np.float32),
                )

    rows = []
    qids = sorted(item_inputs)
    for start in range(0, len(qids), 512):
        chunk = qids[start : start + 512]
        q_tensor = torch.tensor(chunk, dtype=torch.long)
        co_tensor = torch.tensor(
            [item_inputs[qid][0] for qid in chunk], dtype=torch.long
        )
        concepts = torch.from_numpy(
            np.stack([item_inputs[qid][1] for qid in chunk])
        )
        attrs = torch.from_numpy(
            np.stack([item_inputs[qid][2] for qid in chunk])
        )
        response = torch.zeros(len(chunk), dtype=torch.float32)
        memory = model.M_c.unsqueeze(0).expand(len(chunk), -1, -1).clone()
        q_t, _, q_hat, _ = model.mfe(
            q_id=q_tensor,
            co_idx=co_tensor,
            response=response,
            e_t=attrs,
        )
        beta_t, rho_t = model.selective_perception(q_t, memory, concepts)
        rho_flat = rho_t.squeeze(-1)
        mirt = model.mirt
        if mirt.attr_dim > 0:
            difficulty_input = torch.cat([attrs, q_hat, q_t, rho_flat], dim=-1)
        else:
            difficulty_input = torch.cat([q_hat, q_t, rho_flat], dim=-1)
        difficulty = mirt.difficulty_ffn(difficulty_input).squeeze(-1)

        if getattr(mirt, "use_item_disc", False):
            if mirt.attr_dim > 0:
                disc_input = torch.cat([attrs, q_hat, q_t], dim=-1)
            else:
                disc_input = torch.cat([q_hat, q_t], dim=-1)
            raw_disc = mirt.discrimination_ffn(disc_input)
            discrimination = (
                mirt.item_disc_min
                + (mirt.item_disc_max - mirt.item_disc_min)
                * torch.sigmoid(raw_disc)
            ).squeeze(-1)
        else:
            discrimination = torch.ones_like(difficulty)
        tag_count = concepts.sum(dim=1)
        tag_mass = (beta_t.squeeze(-1) * concepts).sum(dim=1)
        for index, qid in enumerate(chunk):
            rows.append(
                {
                    "fold_id": fold_id,
                    "question_id": qid,
                    "canonical_difficulty_initial_memory": float(difficulty[index]),
                    "canonical_discrimination_initial_memory": float(
                        discrimination[index]
                    ),
                    "canonical_tagged_attention_mass": float(tag_mass[index]),
                    "expert_tag_count": int(tag_count[index]),
                    "reference_state": "learned_initial_memory",
                    "item_attributes": "recomputed_from_inner_train_students",
                }
            )
    return pd.DataFrame(rows)


def difficulty_invariance(item_stats: pd.DataFrame, fold_id: int) -> dict[str, Any]:
    conditional = item_stats.dropna(
        subset=["conditional_difficulty_mean", "conditional_difficulty_sd"]
    )
    if conditional.empty:
        return {"fold_id": fold_id, "n_items": 0}
    between = float(
        np.var(conditional["conditional_difficulty_mean"].to_numpy(dtype=float), ddof=1)
    )
    within = float(
        np.average(
            np.square(conditional["conditional_difficulty_sd"].to_numpy(dtype=float)),
            weights=conditional["heldout_observations"].to_numpy(dtype=float),
        )
    )
    total = between + within
    return {
        "fold_id": fold_id,
        "n_items": int(len(conditional)),
        "between_item_variance": between,
        "mean_within_item_variance": within,
        "icc_like_ratio": between / total if total > 0.0 else None,
        "median_within_item_sd": float(
            conditional["conditional_difficulty_sd"].median()
        ),
        "p95_within_item_sd": float(
            conditional["conditional_difficulty_sd"].quantile(0.95)
        ),
        "estimand": "held-out conditional difficulty; not canonical neutral-state difficulty",
    }


def aggregate_item_difficulty_to_kcs(
    item_stats: pd.DataFrame,
    question_kcs: dict[int, np.ndarray],
    fold_id: int,
) -> pd.DataFrame:
    rows = []
    for row in item_stats.itertuples(index=False):
        kcs = question_kcs.get(int(row.question_id), np.asarray([], dtype=int))
        if not kcs.size:
            continue
        weight = 1.0 / kcs.size
        difficulty_value = (
            float(row.canonical_difficulty_initial_memory)
            if hasattr(row, "canonical_difficulty_initial_memory")
            and np.isfinite(float(row.canonical_difficulty_initial_memory))
            else float(row.conditional_difficulty_mean)
        )
        for kc_id in kcs:
            rows.append(
                {
                    "fold_id": fold_id,
                    "kc_id": int(kc_id),
                    "weighted_difficulty": (
                        difficulty_value * weight
                    ),
                    "weight": weight,
                    "item_id": int(row.question_id),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    result = (
        frame.groupby(["fold_id", "kc_id"], as_index=False)
        .agg(
            weighted_sum=("weighted_difficulty", "sum"),
            total_weight=("weight", "sum"),
            n_items=("item_id", "nunique"),
        )
    )
    result["neural_kc_difficulty"] = (
        result["weighted_sum"] / result["total_weight"]
    )
    result["neural_estimand"] = (
        "fractionally_aggregated_canonical_initial_memory_difficulty"
        if "canonical_difficulty_initial_memory" in item_stats.columns
        else "fractionally_aggregated_conditional_item_difficulty"
    )
    return result.drop(columns=["weighted_sum", "total_weight"])


def load_irt_records(run: Path, fold_id: int, model: str) -> list[dict[str, Any]]:
    path = run / "folds" / f"fold_{fold_id}" / model / "diagnostics.pkl"
    if not path.exists():
        return []
    payload = load_pickle(path)
    return payload.get("records", [])


def load_learning_records(
    run: Path, fold_id: int, model: str
) -> list[dict[str, Any]]:
    path = run / "folds" / f"fold_{fold_id}" / model / "diagnostics.pkl"
    if not path.exists():
        return []
    payload = load_pickle(path)
    return payload.get("records", [])


def compare_item_difficulty(
    ctx: RunContext,
    fold_id: int,
    item_stats: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows = []
    for model in IRT_MODELS:
        path = (
            ctx.args.irt_run
            / "folds"
            / f"fold_{fold_id}"
            / model
            / "item_params.csv"
        )
        if not path.exists():
            continue
        reference = pd.read_csv(path)
        merged = item_stats.merge(reference, on="question_id", how="inner")
        merged = merged[merged["train_count"] > 0]
        neural_field = (
            "canonical_difficulty_initial_memory"
            if "canonical_difficulty_initial_memory" in merged.columns
            else "conditional_difficulty_mean"
        )
        rows.append(
            correlation_row(
                merged[neural_field],
                merged["difficulty"],
                fold_id=fold_id,
                level="item",
                neural_estimand=(
                    "canonical_initial_memory_difficulty"
                    if neural_field == "canonical_difficulty_initial_memory"
                    else "heldout_mean_conditional_difficulty"
                ),
                reference_model=model,
                reference_estimand="item_difficulty",
            )
        )
        if (
            "canonical_discrimination_initial_memory" in merged.columns
            and "discrimination" in merged.columns
            and model in {"IRT_2PL", "IRT_QMIRT"}
        ):
            rows.append(
                correlation_row(
                    merged["canonical_discrimination_initial_memory"],
                    merged["discrimination"],
                    fold_id=fold_id,
                    level="item_discrimination",
                    neural_estimand="canonical_initial_memory_discrimination",
                    reference_model=model,
                    reference_estimand="item_discrimination",
                )
            )

    item_analysis_path = (
        ctx.args.learning_run
        / "folds"
        / f"fold_{fold_id}"
        / "LFA"
        / "item_analysis.csv"
    )
    if not item_analysis_path.exists():
        item_analysis_path = (
            ctx.args.learning_run
            / "folds"
            / f"fold_{fold_id}"
            / "PFA"
            / "item_analysis.csv"
        )
    if item_analysis_path.exists():
        reference = pd.read_csv(item_analysis_path)
        merged = item_stats.merge(reference, on="question_id", how="inner")
        merged = merged[merged["train_count"] > 0]
        neural_field = (
            "canonical_difficulty_initial_memory"
            if "canonical_difficulty_initial_memory" in merged.columns
            else "conditional_difficulty_mean"
        )
        rows.append(
            correlation_row(
                merged[neural_field],
                merged["difficulty"],
                fold_id=fold_id,
                level="item",
                neural_estimand=(
                    "canonical_initial_memory_difficulty"
                    if neural_field == "canonical_difficulty_initial_memory"
                    else "heldout_mean_conditional_difficulty"
                ),
                reference_model="ITEM_ANALYSIS",
                reference_estimand="train_only_smoothed_logit_difficulty",
            )
        )
    return rows


def compare_kc_difficulty(
    ctx: RunContext,
    fold_id: int,
    neural_kcs: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows = []
    for model in LEARNING_MODELS:
        path = (
            ctx.args.learning_run
            / "folds"
            / f"fold_{fold_id}"
            / model
            / "kc_params.csv"
        )
        if not path.exists():
            continue
        reference = pd.read_csv(path)
        merged = neural_kcs.merge(reference, on="kc_id", how="inner")
        merged = merged[merged["train_opportunities"] > 0]
        rows.append(
            correlation_row(
                merged["neural_kc_difficulty"],
                merged["kc_difficulty"],
                fold_id=fold_id,
                level="kc",
                neural_estimand=(
                    str(merged["neural_estimand"].iloc[0])
                    if "neural_estimand" in merged and not merged.empty
                    else "fractionally_aggregated_conditional_item_difficulty"
                ),
                reference_model=model,
                reference_estimand="negative_canonical_kc_intercept",
            )
        )
    return rows


def neural_student_summaries(
    records: list[dict[str, Any]],
    fold_id: int,
) -> pd.DataFrame:
    rows = []
    for record in records:
        ability = np.asarray(record.get("ability", []), dtype=float)
        if ability.size == 0:
            continue
        rows.append(
            {
                "fold_id": fold_id,
                "student_id": int(record["student_id"]),
                "effective_ability_mean": float(np.mean(ability)),
                "effective_ability_last": float(ability[-1]),
                "effective_ability_sd": float(np.std(ability)),
            }
        )
    return pd.DataFrame(rows)


def compare_student_proficiency(
    ctx: RunContext,
    fold_id: int,
    neural_students: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model in ("IRT_1PL", "IRT_2PL"):
        records = load_irt_records(ctx.args.irt_run, fold_id, model)
        reference = pd.DataFrame(
            [
                {
                    "student_id": int(record["student_id"]),
                    "reference_proficiency": float(
                        np.asarray(record["theta_posthoc"]).reshape(-1)[0]
                    ),
                }
                for record in records
            ]
        )
        if reference.empty:
            continue
        merged = neural_students.merge(reference, on="student_id", how="inner")
        for field in ("effective_ability_mean", "effective_ability_last"):
            rows.append(
                correlation_row(
                    merged[field],
                    merged["reference_proficiency"],
                    fold_id=fold_id,
                    level="student",
                    neural_estimand=field,
                    reference_model=model,
                    reference_estimand="posthoc_static_theta_construct_only",
                )
            )
    records = load_learning_records(ctx.args.learning_run, fold_id, "LFA")
    reference = pd.DataFrame(
        [
            {
                "student_id": int(record["student_id"]),
                "reference_proficiency": float(
                    record["student_proficiency_posthoc"]
                ),
            }
            for record in records
        ]
    )
    if not reference.empty:
        merged = neural_students.merge(reference, on="student_id", how="inner")
        for field in ("effective_ability_mean", "effective_ability_last"):
            rows.append(
                correlation_row(
                    merged[field],
                    merged["reference_proficiency"],
                    fold_id=fold_id,
                    level="student",
                    neural_estimand=field,
                    reference_model="LFA",
                    reference_estimand="posthoc_student_intercept_construct_only",
                )
            )
    return rows


def mastery_rows(
    records: list[dict[str, Any]],
    question_kcs: dict[int, np.ndarray],
    fold_id: int,
    field: str,
    score_name: str,
    alpha_weighted: bool = False,
) -> pd.DataFrame:
    rows = []
    for record in records:
        n = int(record["seq_len"])
        q_ids = np.asarray(record["q_ids"], dtype=int)[:n]
        responses = np.asarray(record["actual_response"], dtype=float)[:n]
        scores = np.asarray(record.get(field, []), dtype=float)[:n]
        alpha = np.asarray(record.get("alpha", []), dtype=float)[:n]
        if scores.ndim != 2:
            continue
        for step, (qid, response) in enumerate(zip(q_ids, responses)):
            kcs = question_kcs.get(int(qid), np.asarray([], dtype=int))
            for kc_id in kcs:
                value = scores[step, kc_id]
                if alpha_weighted and alpha.ndim == 2:
                    value *= alpha[step, kc_id]
                rows.append(
                    {
                        "fold_id": fold_id,
                        "student_id": int(record["student_id"]),
                        "question_id": int(qid),
                        "kc_id": int(kc_id),
                        "response": float(response),
                        "score": float(value),
                        "score_name": score_name,
                    }
                )
    return pd.DataFrame(rows)


def history_mastery_rows(
    records: list[dict[str, Any]],
    question_kcs: dict[int, np.ndarray],
    fold_id: int,
) -> pd.DataFrame:
    rows = []
    if not records:
        return pd.DataFrame(rows)
    num_kcs = max(
        (int(kc) for values in question_kcs.values() for kc in values),
        default=-1,
    ) + 1
    for record in records:
        successes = np.zeros(num_kcs, dtype=float)
        opportunities = np.zeros(num_kcs, dtype=float)
        for qid, response in zip(record["q_ids"], record["actual_response"]):
            kcs = question_kcs.get(int(qid), np.asarray([], dtype=int))
            for kc_id in kcs:
                rows.append(
                    {
                        "fold_id": fold_id,
                        "student_id": int(record["student_id"]),
                        "question_id": int(qid),
                        "kc_id": int(kc_id),
                        "response": float(response),
                        "score": float(
                            (successes[kc_id] + 1.0)
                            / (opportunities[kc_id] + 2.0)
                        ),
                        "score_name": "causal_smoothed_response_history",
                    }
                )
            opportunities[kcs] += 1.0
            if float(response) >= 0.5:
                successes[kcs] += 1.0
    return pd.DataFrame(rows)


def item_controlled_doa(frame: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Calculate pairwise DOA only among students answering the same item."""

    kc_rows = []
    if frame.empty:
        return {"doa_micro": None, "doa_macro_kc": None, "pairs": 0}, pd.DataFrame()
    for kc_id, kc_frame in frame.groupby("kc_id"):
        concordant = 0
        comparable = 0
        contributing_items = 0
        for _, item_frame in kc_frame.groupby("question_id"):
            # Repeated attempts by one student must not create self-comparisons.
            item_frame = item_frame.drop_duplicates("student_id", keep="first")
            scores = item_frame["score"].to_numpy(dtype=float)
            outcomes = item_frame["response"].to_numpy(dtype=float)
            n = len(item_frame)
            if n < 2:
                continue
            i, j = np.triu_indices(n, 1)
            score_delta = scores[i] - scores[j]
            outcome_delta = outcomes[i] - outcomes[j]
            valid = (
                np.isfinite(score_delta)
                & (score_delta != 0.0)
                & (outcome_delta != 0.0)
            )
            if not valid.any():
                continue
            contributing_items += 1
            comparable += int(valid.sum())
            concordant += int(
                np.sum(np.sign(score_delta[valid]) == np.sign(outcome_delta[valid]))
            )
        kc_rows.append(
            {
                "kc_id": int(kc_id),
                "doa": concordant / comparable if comparable else None,
                "concordant_pairs": concordant,
                "comparable_pairs": comparable,
                "contributing_items": contributing_items,
            }
        )
    by_kc = pd.DataFrame(kc_rows)
    valid = by_kc.dropna(subset=["doa"]) if not by_kc.empty else by_kc
    total_pairs = int(valid["comparable_pairs"].sum()) if not valid.empty else 0
    total_concordant = int(valid["concordant_pairs"].sum()) if not valid.empty else 0
    return (
        {
            "doa_micro": total_concordant / total_pairs if total_pairs else None,
            "doa_macro_kc": float(valid["doa"].mean()) if not valid.empty else None,
            "pairs": total_pairs,
            "n_kcs": int(len(valid)),
        },
        by_kc,
    )


def shuffled_control(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    shuffled = frame.copy()
    for _, indices in shuffled.groupby(["kc_id", "question_id"]).groups.items():
        indices = list(indices)
        shuffled.loc[indices, "score"] = rng.permutation(
            shuffled.loc[indices, "score"].to_numpy()
        )
    shuffled["score_name"] = "within_item_shuffled_control"
    return shuffled


def doa_for_fold(
    ctx: RunContext,
    fold_id: int,
    neural_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[pd.DataFrame]]:
    score_frames = [
        mastery_rows(
            neural_records,
            ctx.question_kcs,
            fold_id,
            "mastery_raw",
            "neural_raw_mastery",
        ),
        mastery_rows(
            neural_records,
            ctx.question_kcs,
            fold_id,
            "mastery_raw",
            "neural_attention_weighted_mastery",
            alpha_weighted=True,
        ),
        history_mastery_rows(neural_records, ctx.question_kcs, fold_id),
    ]
    for model in LEARNING_MODELS:
        records = load_learning_records(ctx.args.learning_run, fold_id, model)
        if records:
            score_frames.append(
                mastery_rows(
                    records,
                    ctx.question_kcs,
                    fold_id,
                    "kc_state",
                    f"{model.lower()}_causal_kc_state",
                )
            )
    if not score_frames[0].empty:
        score_frames.append(shuffled_control(score_frames[0], ctx.args.seed + fold_id))

    summaries: list[dict[str, Any]] = []
    detail_frames: list[pd.DataFrame] = []
    for score_frame in score_frames:
        if score_frame.empty:
            continue
        name = str(score_frame["score_name"].iloc[0])
        summary, detail = item_controlled_doa(score_frame)
        summaries.append({"fold_id": fold_id, "score_name": name, **summary})
        if not detail.empty:
            detail["fold_id"] = fold_id
            detail["score_name"] = name
            detail_frames.append(detail)
    return summaries, detail_frames


def margin_and_faithfulness(
    records: list[dict[str, Any]],
    question_kcs: dict[int, np.ndarray],
    fold_id: int,
    c_theta: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    margin_rows = []
    top_effects: list[float] = []
    off_tag_effects: list[float] = []
    ability_sign_violations = 0
    difficulty_sign_violations = 0
    evaluated = 0
    for record in records:
        n = int(record["seq_len"])
        ability = np.asarray(record["ability"], dtype=float)[:n]
        difficulty = np.asarray(record["difficulty"], dtype=float)[:n]
        response = np.asarray(record["actual_response"], dtype=float)[:n]
        prediction = np.asarray(record["pred_response"], dtype=float)[:n]
        disc = np.asarray(record.get("item_disc", np.ones(n)), dtype=float)[:n]
        alpha = np.asarray(record.get("alpha", []), dtype=float)[:n]
        mastery = np.asarray(record.get("mastery_raw", []), dtype=float)[:n]
        sigma = np.asarray(record.get("sigma_mirt", prediction), dtype=float)[:n]
        q_ids = np.asarray(record["q_ids"], dtype=int)[:n]
        for step in range(n):
            margin_rows.append(
                {
                    "fold_id": fold_id,
                    "margin": float(ability[step] - difficulty[step]),
                    "response": float(response[step]),
                    "prediction": float(prediction[step]),
                }
            )
            scale = c_theta * disc[step]
            evaluated += 1
            ability_sign_violations += int(scale < 0.0)
            difficulty_sign_violations += int(-scale > 0.0)
            if alpha.ndim != 2 or mastery.ndim != 2:
                continue
            contributions = alpha[step] * mastery[step]
            if not np.isfinite(contributions).any():
                continue
            base_sigma = float(np.clip(sigma[step], EPS, 1.0 - EPS))
            base_logit = math.log(base_sigma / (1.0 - base_sigma))
            top = int(np.nanargmax(np.abs(contributions)))
            removed = 1.0 / (
                1.0 + math.exp(-float(np.clip(
                    base_logit - scale * contributions[top], -30.0, 30.0
                )))
            )
            top_effects.append(abs(base_sigma - removed))
            expert = set(int(kc) for kc in question_kcs.get(int(q_ids[step]), []))
            off_tag = [kc for kc in range(contributions.size) if kc not in expert]
            if off_tag:
                off = off_tag[int(np.nanargmax(np.abs(contributions[off_tag])))]
                removed_off = 1.0 / (
                    1.0 + math.exp(-float(np.clip(
                        base_logit - scale * contributions[off], -30.0, 30.0
                    )))
                )
                off_tag_effects.append(abs(base_sigma - removed_off))
    audit = {
        "fold_id": fold_id,
        "n_states": evaluated,
        "ability_monotonicity_violation_rate": (
            ability_sign_violations / evaluated if evaluated else None
        ),
        "difficulty_monotonicity_violation_rate": (
            difficulty_sign_violations / evaluated if evaluated else None
        ),
        "top_kc_removal_abs_probability_change_mean": (
            float(np.mean(top_effects)) if top_effects else None
        ),
        "top_kc_removal_abs_probability_change_p95": (
            float(np.quantile(top_effects, 0.95)) if top_effects else None
        ),
        "max_off_tag_kc_removal_abs_probability_change_mean": (
            float(np.mean(off_tag_effects)) if off_tag_effects else None
        ),
        "max_off_tag_kc_removal_abs_probability_change_p95": (
            float(np.quantile(off_tag_effects, 0.95)) if off_tag_effects else None
        ),
        "faithfulness_scope": (
            "analytical intervention on alpha*mastery in the MIRT logit; "
            "does not rerun downstream memory dynamics"
        ),
    }
    return pd.DataFrame(margin_rows), audit


def bin_margin(frame: pd.DataFrame, n_bins: int) -> pd.DataFrame:
    if frame.empty:
        return frame
    parts = []
    group_cols = ["fold_id"]
    if "model_tag" in frame.columns:
        group_cols.insert(0, "model_tag")
    for keys, fold in frame.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        labels = dict(zip(group_cols, keys))
        fold = fold.copy()
        try:
            fold["margin_bin"] = pd.qcut(
                fold["margin"], q=n_bins, labels=False, duplicates="drop"
            )
        except ValueError:
            continue
        part = (
            fold.groupby("margin_bin", as_index=False)
            .agg(
                margin_mean=("margin", "mean"),
                margin_min=("margin", "min"),
                margin_max=("margin", "max"),
                observed_correct=("response", "mean"),
                predicted_correct=("prediction", "mean"),
                n=("response", "size"),
            )
        )
        part["fold_id"] = int(labels["fold_id"])
        if "model_tag" in labels:
            part["model_tag"] = str(labels["model_tag"])
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def cross_fold_reliability(item_stats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    model_groups = (
        item_stats.groupby("model_tag")
        if "model_tag" in item_stats.columns
        else [(None, item_stats)]
    )
    fields = [
        ("conditional_difficulty_mean", "heldout_mean_conditional_difficulty"),
        ("canonical_difficulty_initial_memory", "canonical_initial_memory_difficulty"),
        ("conditional_discrimination_mean", "heldout_mean_conditional_discrimination"),
        ("canonical_discrimination_initial_memory", "canonical_initial_memory_discrimination"),
    ]
    for model_tag, model_frame in model_groups:
        fold_ids = sorted(model_frame["fold_id"].unique())
        for field, estimand in fields:
            if field not in model_frame.columns:
                continue
            for index, fold_a in enumerate(fold_ids):
                a = model_frame[model_frame["fold_id"] == fold_a][["question_id", field]]
                for fold_b in fold_ids[index + 1 :]:
                    b = model_frame[model_frame["fold_id"] == fold_b][["question_id", field]]
                    merged = a.merge(b, on="question_id", suffixes=("_a", "_b"))
                    row = correlation_row(
                        merged[f"{field}_a"],
                        merged[f"{field}_b"],
                        fold_a=int(fold_a),
                        fold_b=int(fold_b),
                        level="item",
                        estimand=estimand,
                    )
                    if model_tag is not None:
                        row["model_tag"] = str(model_tag)
                    rows.append(row)
    return pd.DataFrame(rows)


def summarise_correlations(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if frame.empty:
        return pd.DataFrame(rows)
    group_cols = [
        "model_tag",
        "level",
        "neural_estimand",
        "reference_model",
        "reference_estimand",
    ]
    for keys, group in frame.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        for metric in ("pearson", "spearman", "kendall"):
            summary = summarise_fold_metric(group[metric].tolist())
            if summary is None:
                continue
            for key, value in summary.items():
                if key != "values":
                    row[f"{metric}_{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_doa(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if frame.empty:
        return pd.DataFrame(rows)
    group_cols = ["score_name"]
    if "model_tag" in frame.columns:
        group_cols.insert(0, "model_tag")
    for keys, group in frame.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = dict(zip(group_cols, keys))
        for metric in ("doa_micro", "doa_macro_kc"):
            summary = summarise_fold_metric(group[metric].tolist())
            if summary is None:
                continue
            for key, value in summary.items():
                if key != "values":
                    row[f"{metric}_{key}"] = value
        row["total_comparable_pairs"] = int(group["pairs"].sum())
        row["folds"] = int(group["fold_id"].nunique())
        rows.append(row)
    return pd.DataFrame(rows)


def predictive_metric_table(ctx: RunContext) -> pd.DataFrame:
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
    rows = []
    for family, run, models in (
        ("IRT", ctx.args.irt_run, IRT_MODELS),
        ("learning_factor", ctx.args.learning_run, LEARNING_MODELS),
    ):
        for fold_id in ctx.fold_ids:
            for model in models:
                path = (
                    run
                    / "folds"
                    / f"fold_{fold_id}"
                    / model
                    / "fold_metrics.json"
                )
                if not path.exists():
                    continue
                metrics = read_json(path)
                for metric in metric_names:
                    value = metrics.get(metric)
                    if value is None or not np.isfinite(float(value)):
                        continue
                    rows.append(
                        {
                            "family": family,
                            "model": model,
                            "fold_id": fold_id,
                            "metric": metric,
                            "value": float(value),
                            "causal": bool(metrics.get("causal_metrics", True)),
                            "all_test_students_unseen_during_fit": True,
                        }
                    )
    return pd.DataFrame(rows)


def neural_predictive_metric_rows(
    records: list[dict[str, Any]], model_tag: str, fold_id: int
) -> pd.DataFrame:
    """Calculate the same held-out metrics for a neural diagnostic fold."""

    targets, probabilities, student_slices = flatten_record_predictions(records)
    metrics = binary_metrics(targets, probabilities, student_slices)
    rows = []
    for metric, value in metrics.items():
        if isinstance(value, bool) or value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(numeric):
            continue
        rows.append(
            {
                "family": "neural",
                "model": model_tag,
                "fold_id": fold_id,
                "metric": metric,
                "value": numeric,
                "causal": True,
                "all_test_students_unseen_during_fit": True,
            }
        )
    return pd.DataFrame(rows)


def compare_neural_models(
    item_stats: pd.DataFrame,
    kc_stats: pd.DataFrame,
    student_stats: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Compare matching estimands from independently selected neural variants."""

    if item_stats.empty or "model_tag" not in item_stats.columns:
        return []
    models = sorted(item_stats["model_tag"].dropna().unique())
    specifications = [
        (item_stats, "question_id", "item", "canonical_difficulty_initial_memory"),
        (item_stats, "question_id", "item_discrimination", "canonical_discrimination_initial_memory"),
        (kc_stats, "kc_id", "kc", "neural_kc_difficulty"),
        (student_stats, "student_id", "student", "effective_ability_mean"),
        (student_stats, "student_id", "student", "effective_ability_last"),
    ]
    rows: list[dict[str, Any]] = []
    for model_index, model_a in enumerate(models):
        for model_b in models[model_index + 1 :]:
            for frame, entity, level, field in specifications:
                if frame.empty or field not in frame.columns or "model_tag" not in frame.columns:
                    continue
                common_folds = sorted(
                    set(frame.loc[frame["model_tag"] == model_a, "fold_id"])
                    & set(frame.loc[frame["model_tag"] == model_b, "fold_id"])
                )
                for fold_id in common_folds:
                    columns = [entity, field]
                    a = frame[(frame["model_tag"] == model_a) & (frame["fold_id"] == fold_id)][columns]
                    b = frame[(frame["model_tag"] == model_b) & (frame["fold_id"] == fold_id)][columns]
                    merged = a.merge(b, on=entity, suffixes=("_a", "_b"))
                    rows.append(
                        correlation_row(
                            merged[f"{field}_a"],
                            merged[f"{field}_b"],
                            model_tag=str(model_a),
                            fold_id=int(fold_id),
                            level=level,
                            neural_estimand=field,
                            reference_model=f"NEURAL:{model_b}",
                            reference_estimand=field,
                        )
                    )
    return rows


def load_synthetic5_summary(run: Path | None, output_dir: Path) -> pd.DataFrame:
    if run is None:
        return pd.DataFrame()
    run = run.expanduser().resolve()
    path = run / "benchmark_summary.csv" if run.is_dir() else run
    if not path.exists():
        raise FileNotFoundError(
            f"Synthetic-5 summary not found at {path}. Run "
            "`python synthetic5_benchmark.py report --run-dir <run>` first."
        )
    frame = pd.read_csv(path)
    frame.to_csv(output_dir / "synthetic5_benchmark_summary.csv", index=False)
    return frame


def difficulty_distribution_summary(
    item_stats: pd.DataFrame,
    model_configs: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Summarise canonical difficulty scale use and conditional variation."""
    rows: list[dict[str, Any]] = []
    if item_stats.empty or "canonical_difficulty_initial_memory" not in item_stats:
        return pd.DataFrame()
    for model_tag, group in item_stats.groupby("model_tag"):
        values = pd.to_numeric(
            group["canonical_difficulty_initial_memory"], errors="coerce"
        ).dropna().to_numpy(dtype=float)
        conditional_sd = pd.to_numeric(
            group["conditional_difficulty_sd"], errors="coerce"
        ).dropna().to_numpy(dtype=float)
        if values.size == 0:
            continue
        activation = (
            "tanh"
            if bool(model_configs.get(str(model_tag), {}).get("tanh_difficulty", False))
            else "sigmoid"
        )
        boundary = (
            np.abs(values) >= 0.99
            if activation == "tanh"
            else (values <= 0.01) | (values >= 0.99)
        )
        rows.append(
            {
                "model_tag": model_tag,
                "activation": activation,
                "n_item_fold_estimates": int(values.size),
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                "minimum": float(np.min(values)),
                "q05": float(np.percentile(values, 5)),
                "median": float(np.median(values)),
                "q95": float(np.percentile(values, 95)),
                "maximum": float(np.max(values)),
                "boundary_rate": float(np.mean(boundary)),
                "conditional_sd_median": (
                    float(np.median(conditional_sd)) if conditional_sd.size else float("nan")
                ),
                "conditional_sd_p95": (
                    float(np.percentile(conditional_sd, 95))
                    if conditional_sd.size
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)




def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--ablation-batch", type=Path, default=DEFAULT_BATCH)
    parser.add_argument(
        "--model-tag",
        dest="model_tag_values",
        action="append",
        default=None,
        help="Neural model tag to compare; repeat for multiple variants.",
    )
    parser.add_argument(
        "--model-tags",
        nargs="+",
        default=None,
        help="Space-separated alternative to repeated --model-tag arguments.",
    )
    parser.add_argument("--irt-run", type=Path, required=True)
    parser.add_argument("--learning-run", type=Path, required=True)
    parser.add_argument(
        "--synthetic5-run",
        type=Path,
        default=None,
        help="Optional Synthetic-5 run directory (or benchmark_summary.csv).",
    )
    parser.add_argument("--dataset", choices=DATASET_CHOICES, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--max-seq-len", type=int, default=200)
    parser.add_argument("--min-seq-len", type=int, default=10)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--margin-bins", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    requested_tags = (args.model_tag_values or []) + (args.model_tags or [])
    model_tags = list(dict.fromkeys(requested_tags or ["A1_exkt_full"]))
    source_metadata_by_model = {
        model_tag: read_json(args.ablation_batch / model_tag / "run_metadata.json")
        for model_tag in model_tags
    }
    model_configs = {}
    for model_tag in model_tags:
        config_path = args.ablation_batch / model_tag / "resolved_model_config.json"
        model_configs[model_tag] = read_json(config_path) if config_path.exists() else {}
    for model_tag, source_metadata in source_metadata_by_model.items():
        args.dataset = resolve_artifact_dataset(
            source_metadata, args.dataset, str(args.ablation_batch / model_tag)
        )
    paths = resolve_dataset_paths(args.dataset, ROOT, processed_dir=args.processed_dir)
    args.processed_dir = paths.processed_dir
    args.irt_run = args.irt_run.expanduser().resolve()
    args.learning_run = args.learning_run.expanduser().resolve()
    tag = args.tag or "latent_validation_" + datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir = args.output_root / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    fold_sets = []
    for model_tag in model_tags:
        summary = read_json(args.ablation_batch / model_tag / "summary_metrics.json")
        fold_sets.append({int(value) for value in summary["fold_ids"]})
    for label, run in (("IRT", args.irt_run), ("learning-factor", args.learning_run)):
        metadata_path = run / "run_metadata.json"
        if not metadata_path.exists():
            continue
        metadata = read_json(metadata_path)
        resolve_artifact_dataset(metadata, args.dataset, f"{label} run {run}")
        if metadata.get("fold_ids"):
            fold_sets.append({int(value) for value in metadata["fold_ids"]})
    fold_ids = sorted(set.intersection(*fold_sets))
    if not fold_ids:
        raise ValueError("The selected neural models have no common folds.")
    if args.max_folds is not None:
        fold_ids = fold_ids[: args.max_folds]
    question_kcs, questions, kcs = load_question_kcs(args.processed_dir)
    sequences = load_sequences(args.processed_dir, args.max_seq_len, args.min_seq_len)
    contexts = {
        model_tag: RunContext(
            args=args,
            run_dir=run_dir,
            processed_dir=args.processed_dir,
            question_kcs=question_kcs,
            questions=questions,
            kcs=kcs,
            sequences=sequences,
            fold_ids=fold_ids,
            model_tag=model_tag,
        )
        for model_tag in model_tags
    }

    item_parts = []
    kc_parts = []
    student_parts = []
    correlation_rows = []
    invariance_rows = []
    doa_rows = []
    doa_detail_parts = []
    margin_parts = []
    audits = []
    neural_predictive_parts = []
    join_protocols: dict[str, dict[int, str]] = {}

    for model_tag, ctx in contexts.items():
        join_protocols[model_tag] = {}
        config = model_configs[model_tag]
        for fold_id in fold_ids:
            print(f"Analysing {model_tag}, fold {fold_id}...")
            records = load_neural_records(ctx, fold_id)
            join_protocols[model_tag][fold_id] = (
                "explicit"
                if all(record.get("student_id_join") == "explicit" for record in records)
                else "legacy_recovered"
            )
            items = neural_item_stats(records, fold_id)
            canonical_items = canonical_item_parameters(ctx, fold_id)
            if not canonical_items.empty:
                items = items.merge(
                    canonical_items,
                    on=["fold_id", "question_id"],
                    how="outer",
                )
            items["model_tag"] = model_tag
            item_parts.append(items)
            invariance = difficulty_invariance(items, fold_id)
            invariance["model_tag"] = model_tag
            invariance_rows.append(invariance)
            neural_kcs = aggregate_item_difficulty_to_kcs(items, question_kcs, fold_id)
            neural_kcs["model_tag"] = model_tag
            kc_parts.append(neural_kcs)
            students = neural_student_summaries(records, fold_id)
            students["model_tag"] = model_tag
            student_parts.append(students)

            fold_correlations = (
                compare_item_difficulty(ctx, fold_id, items)
                + compare_kc_difficulty(ctx, fold_id, neural_kcs)
                + compare_student_proficiency(ctx, fold_id, students)
            )
            for row in fold_correlations:
                row["model_tag"] = model_tag
            correlation_rows.extend(fold_correlations)

            fold_doa, fold_doa_details = doa_for_fold(ctx, fold_id, records)
            for row in fold_doa:
                row["model_tag"] = model_tag
            for detail in fold_doa_details:
                detail["model_tag"] = model_tag
            doa_rows.extend(fold_doa)
            doa_detail_parts.extend(fold_doa_details)

            margin, audit = margin_and_faithfulness(
                records,
                question_kcs,
                fold_id,
                float(config.get("c_theta", 1.0)),
            )
            margin["model_tag"] = model_tag
            audit["model_tag"] = model_tag
            margin_parts.append(margin)
            audits.append(audit)
            neural_predictive_parts.append(
                neural_predictive_metric_rows(records, model_tag, fold_id)
            )

    item_stats = pd.concat(item_parts, ignore_index=True) if item_parts else pd.DataFrame()
    kc_stats = pd.concat(kc_parts, ignore_index=True) if kc_parts else pd.DataFrame()
    student_stats = (
        pd.concat(student_parts, ignore_index=True) if student_parts else pd.DataFrame()
    )
    correlation_rows.extend(compare_neural_models(item_stats, kc_stats, student_stats))
    correlations = pd.DataFrame(correlation_rows)
    correlation_summary = summarise_correlations(correlations)
    invariance = pd.DataFrame(invariance_rows)
    doa_foldwise = pd.DataFrame(doa_rows)
    doa_summary = summarise_doa(doa_foldwise)
    doa_details = (
        pd.concat(doa_detail_parts, ignore_index=True)
        if doa_detail_parts
        else pd.DataFrame()
    )
    margins = pd.concat(margin_parts, ignore_index=True) if margin_parts else pd.DataFrame()
    margin_bins = bin_margin(margins, args.margin_bins)
    reliability = cross_fold_reliability(item_stats) if not item_stats.empty else pd.DataFrame()
    reference_ctx = contexts[model_tags[0]]
    predictive_parts = [predictive_metric_table(reference_ctx), *neural_predictive_parts]
    predictive_foldwise = pd.concat(
        [part for part in predictive_parts if not part.empty], ignore_index=True
    ) if any(not part.empty for part in predictive_parts) else pd.DataFrame()
    predictive_summary_rows = []
    if not predictive_foldwise.empty:
        for (family, model, metric), group in predictive_foldwise.groupby(
            ["family", "model", "metric"]
        ):
            metric_summary = summarise_fold_metric(group["value"])
            if metric_summary is not None:
                predictive_summary_rows.append(
                    {
                        "family": family,
                        "model": model,
                        "metric": metric,
                        **{
                            key: value
                            for key, value in metric_summary.items()
                            if key != "values"
                        },
                    }
                )
    predictive_summary = pd.DataFrame(predictive_summary_rows)
    synthetic_summary = load_synthetic5_summary(args.synthetic5_run, run_dir)
    difficulty_summary = difficulty_distribution_summary(item_stats, model_configs)

    item_stats.to_csv(run_dir / "difficulty_item_stats.csv", index=False)
    kc_stats.to_csv(run_dir / "difficulty_kc_aggregates.csv", index=False)
    student_stats.to_csv(run_dir / "student_proficiency_summaries.csv", index=False)
    correlations.to_csv(run_dir / "correlations_foldwise.csv", index=False)
    correlation_summary.to_csv(run_dir / "correlations_summary.csv", index=False)
    invariance.to_csv(run_dir / "difficulty_invariance.csv", index=False)
    difficulty_summary.to_csv(
        run_dir / "difficulty_distribution_summary.csv", index=False
    )
    doa_foldwise.to_csv(run_dir / "doa_foldwise.csv", index=False)
    doa_summary.to_csv(run_dir / "doa_summary.csv", index=False)
    doa_details.to_csv(run_dir / "doa_by_kc.csv", index=False)
    margin_bins.to_csv(run_dir / "margin_calibration.csv", index=False)
    reliability.to_csv(run_dir / "cross_fold_reliability.csv", index=False)
    predictive_foldwise.to_csv(
        run_dir / "predictive_metrics_foldwise.csv", index=False
    )
    predictive_summary.to_csv(
        run_dir / "predictive_metrics_summary.csv", index=False
    )
    write_json(
        run_dir / "interpretability_audit.json",
        sanitise_for_json({"folds": audits}),
    )
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": args.dataset,
        "model_tag": model_tags[0] if len(model_tags) == 1 else None,
        "model_tags": model_tags,
        "ablation_batch": str(args.ablation_batch),
        "irt_run": str(args.irt_run),
        "learning_run": str(args.learning_run),
        "fold_ids": fold_ids,
        "fold_policy": "intersection across neural and reference runs",
        "student_id_join_by_fold": join_protocols,
        "difficulty_estimands": {
            "primary": "canonical difficulty at learned initial memory",
            "invariance": "heldout conditional difficulty",
        },
        "difficulty_boundary_audit": {
            "sigmoid": "difficulty <= 0.01 or difficulty >= 0.99",
            "tanh": "absolute difficulty >= 0.99",
        },
        "external_validity": "deferred",
        "sequence_perturbation_audit": "separate scripts/audit_sequence_perturbations.py",
        "direct_latent_state_counterfactual": "not implemented",
        "synthetic5_parameter_recovery": (
            str(args.synthetic5_run) if args.synthetic5_run is not None else "not supplied"
        ),
    }
    write_json(run_dir / "run_metadata.json", sanitise_for_json(metadata))
    print(f"Latent-validation data written to {run_dir}")


if __name__ == "__main__":
    main()
