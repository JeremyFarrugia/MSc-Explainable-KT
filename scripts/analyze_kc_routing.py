"""Compute item-level KC routing results from completed ablation diagnostics."""

from __future__ import annotations

import argparse
import json
import math
import pickle
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KC_ROUTING_MODELS = [
    "A1_exkt_full",
    "A19_unmasked_kc_attention",
    "A20_soft_kc_tag_loss",
    "A21_soft_kc_inferred_recency",
]


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_pickle(path: Path) -> dict:
    with path.open("rb") as fh:
        return pickle.load(fh)


def model_dir(batch_dir: Path, model_tag: str) -> Path:
    return batch_dir / model_tag


def fold_dir(batch_dir: Path, model_tag: str, fold_id: int) -> Path:
    return model_dir(batch_dir, model_tag) / "folds" / f"fold_{fold_id}"


def load_model_summary(batch_dir: Path, model_tag: str) -> dict:
    return read_json(model_dir(batch_dir, model_tag) / "summary_metrics.json")


def fold_ids_from_summary(summary: dict) -> list[int]:
    return [int(fold_id) for fold_id in summary.get("fold_ids", [])]


def load_fold_records(batch_dir: Path, model_tag: str, fold_id: int) -> list[dict]:
    path = fold_dir(batch_dir, model_tag, fold_id) / "diagnostics.pkl"
    return load_pickle(path)["records"]


def load_kc_metadata(processed_dir: Path) -> tuple[dict[int, list[int]], dict[int, str]]:
    questions = pd.read_csv(processed_dir / "questions.csv")
    kcs = pd.read_csv(processed_dir / "kcs.csv")
    question_kcs: dict[int, list[int]] = {}
    for row in questions.itertuples(index=False):
        raw = str(getattr(row, "kc_ids", "") or "")
        question_kcs[int(row.question_id)] = [
            int(value) for value in raw.split("|") if value and value.lower() != "nan"
        ]
    kc_names = {
        int(row.kc_id): str(row.kc_name)
        for row in kcs.itertuples(index=False)
    }
    return question_kcs, kc_names


def build_kc_routing_audit(
    batch_dir: Path,
    model_tags: list[str],
    question_kcs: dict[int, list[int]],
    kc_names: dict[int, str],
    max_folds: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build interaction- and item-level leakage tables from saved attention."""
    interactions: list[dict] = []
    accumulators: dict[tuple[str, int], dict[str, Any]] = {}
    fold_accumulators: dict[tuple[str, int, int], dict[str, Any]] = {}
    for model_tag in model_tags:
        summary = load_model_summary(batch_dir, model_tag)
        model_config = summary.get("model_config", {})
        attention_mode = model_config.get("kc_attention_mode", "hard")
        recency_mode = model_config.get("kc_recency_mode", "expert")
        for fold_id in fold_ids_from_summary(summary):
            if max_folds is not None and fold_id >= max_folds:
                continue
            for rec in load_fold_records(batch_dir, model_tag, fold_id):
                seq_len = int(rec["seq_len"])
                q_ids = np.asarray(rec["q_ids"])[:seq_len]
                alpha = np.asarray(rec["alpha"])[:seq_len]
                if alpha.ndim != 2:
                    continue
                for qid_raw, alpha_t in zip(q_ids, alpha):
                    qid = int(qid_raw)
                    tags = [idx for idx in question_kcs.get(qid, []) if idx < len(alpha_t)]
                    if not tags:
                        continue
                    tag_mass = float(np.asarray(alpha_t)[tags].sum())
                    off_tag_mass = float(np.clip(1.0 - tag_mass, 0.0, 1.0))
                    interactions.append(
                        {
                            "model": model_tag,
                            "kc_attention_mode": attention_mode,
                            "kc_recency_mode": recency_mode,
                            "fold_id": fold_id,
                            "question_id": qid,
                            "tagged_attention_mass": tag_mass,
                            "off_tag_attention_mass": off_tag_mass,
                            "expert_tag_count": len(tags),
                        }
                    )
                    key = (model_tag, qid)
                    accumulator = accumulators.setdefault(
                        key,
                        {
                            "tags": tags,
                            "kc_attention_mode": attention_mode,
                            "kc_recency_mode": recency_mode,
                            "tag_mass": [],
                            "off_tag_mass": [],
                            "attention_sum": np.zeros_like(alpha_t, dtype=float),
                            "n": 0,
                        },
                    )
                    accumulator["tag_mass"].append(tag_mass)
                    accumulator["off_tag_mass"].append(off_tag_mass)
                    accumulator["attention_sum"] += alpha_t
                    accumulator["n"] += 1

                    fold_key = (model_tag, fold_id, qid)
                    fold_accumulator = fold_accumulators.setdefault(
                        fold_key,
                        {
                            "tags": tags,
                            "attention_sum": np.zeros_like(alpha_t, dtype=float),
                            "n": 0,
                        },
                    )
                    fold_accumulator["attention_sum"] += alpha_t
                    fold_accumulator["n"] += 1

    item_rows: list[dict] = []
    for (model_tag, qid), values in accumulators.items():
        tags = values["tags"]
        mean_attention = values["attention_sum"] / max(values["n"], 1)
        mean_attention[np.asarray(tags, dtype=int)] = -np.inf
        top_off = [
            int(idx)
            for idx in np.argsort(mean_attention)[::-1]
            if np.isfinite(mean_attention[idx]) and mean_attention[idx] > 1e-12
        ][:3]
        row: dict[str, Any] = {
            "model": model_tag,
            "kc_attention_mode": values["kc_attention_mode"],
            "kc_recency_mode": values["kc_recency_mode"],
            "question_id": qid,
            "n_interactions": values["n"],
            "expert_kc_ids": "|".join(map(str, tags)),
            "expert_kc_names": " | ".join(kc_names.get(idx, f"KC {idx}") for idx in tags),
            "tagged_attention_mass_mean": float(np.mean(values["tag_mass"])),
            "off_tag_attention_mass_mean": float(np.mean(values["off_tag_mass"])),
            "off_tag_attention_mass_p95": float(np.percentile(values["off_tag_mass"], 95)),
        }
        for rank in range(3):
            idx = top_off[rank] if rank < len(top_off) else None
            row[f"top_off_tag_kc_{rank + 1}_id"] = idx
            row[f"top_off_tag_kc_{rank + 1}_name"] = (
                kc_names.get(idx, f"KC {idx}") if idx is not None else ""
            )
            row[f"top_off_tag_kc_{rank + 1}_mean_attention"] = (
                float(mean_attention[idx]) if idx is not None else None
            )
        item_rows.append(row)
    fold_item_rows: list[dict] = []
    for (model_tag, fold_id, qid), values in fold_accumulators.items():
        mean_attention = values["attention_sum"] / max(values["n"], 1)
        tags = values["tags"]
        tag_mass = float(mean_attention[np.asarray(tags, dtype=int)].sum())
        off_tag_mass = float(np.clip(1.0 - tag_mass, 0.0, 1.0))
        off_tag_attention = mean_attention.copy()
        off_tag_attention[np.asarray(tags, dtype=int)] = -np.inf
        finite = np.flatnonzero(np.isfinite(off_tag_attention))
        top_off_tag_kc = (
            int(finite[np.argmax(off_tag_attention[finite])])
            if finite.size
            and off_tag_mass > 1e-8
            and float(np.max(off_tag_attention[finite])) > 1e-8
            else None
        )
        fold_item_rows.append(
            {
                "model": model_tag,
                "fold_id": fold_id,
                "question_id": qid,
                "n_interactions": values["n"],
                "off_tag_attention_mass": off_tag_mass,
                "top_off_tag_kc_id": top_off_tag_kc,
                "attention_vector": mean_attention,
            }
        )
    return (
        pd.DataFrame(interactions),
        pd.DataFrame(item_rows),
        pd.DataFrame(fold_item_rows),
    )


def gini_coefficient(values: np.ndarray | pd.Series) -> float:
    """Return the Gini concentration of finite, non-negative values."""
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan")
    if np.any(array < 0):
        raise ValueError("Gini values must be non-negative.")
    total = float(array.sum())
    if total <= 0.0:
        return 0.0
    ordered = np.sort(array)
    ranks = np.arange(1, len(ordered) + 1, dtype=float)
    return float(
        (2.0 * np.sum(ranks * ordered) / (len(ordered) * total))
        - (len(ordered) + 1.0) / len(ordered)
    )


def _top_share(values: np.ndarray, fraction: float) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values >= 0.0)]
    if values.size == 0 or float(values.sum()) <= 0.0:
        return 0.0
    count = max(1, int(math.ceil(values.size * fraction)))
    return float(np.sort(values)[-count:].sum() / values.sum())


def routing_concentration_summary(
    interactions: pd.DataFrame,
    items: pd.DataFrame,
) -> pd.DataFrame:
    """Summarise whether leakage is broadly distributed or item-localised."""
    rows: list[dict[str, Any]] = []
    for model_tag, group in items.groupby("model"):
        values = group["off_tag_attention_mass_mean"].to_numpy(dtype=float)
        hard_routing = (
            "kc_attention_mode" in group.columns
            and group["kc_attention_mode"].astype(str).eq("hard").all()
        )
        if hard_routing:
            values = np.zeros_like(values)
        interaction_values = interactions.loc[
            interactions["model"] == model_tag, "off_tag_attention_mass"
        ].to_numpy(dtype=float)
        if hard_routing:
            interaction_values = np.zeros_like(interaction_values)
        interaction_weighted_mean = (
            float(np.mean(interaction_values))
            if interaction_values.size
            else float(
                np.average(
                    values,
                    weights=group["n_interactions"].to_numpy(dtype=float),
                )
            )
        )
        rows.append(
            {
                "model": model_tag,
                "n_items": int(len(values)),
                "interaction_weighted_mean": interaction_weighted_mean,
                "item_mean": float(np.mean(values)),
                "item_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "item_median": float(np.median(values)),
                "item_p95": float(np.percentile(values, 95)),
                "item_max": float(np.max(values)),
                "item_gini": gini_coefficient(values),
                "top_5pct_item_share": _top_share(values, 0.05),
                "top_10pct_item_share": _top_share(values, 0.10),
                "items_above_0_20": float(np.mean(values > 0.20)),
            }
        )
    return pd.DataFrame(rows)


def routing_reproducibility_summary(fold_items: pd.DataFrame) -> pd.DataFrame:
    """Compare the same item's mean routing vector across held-out folds."""
    if fold_items.empty:
        return pd.DataFrame()
    pair_rows: list[dict[str, Any]] = []
    for (model_tag, question_id), group in fold_items.groupby(["model", "question_id"]):
        records = list(group.to_dict("records"))
        for left, right in combinations(records, 2):
            a = np.asarray(left["attention_vector"], dtype=float)
            b = np.asarray(right["attention_vector"], dtype=float)
            denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
            pair_rows.append(
                {
                    "model": model_tag,
                    "question_id": int(question_id),
                    "fold_a": int(left["fold_id"]),
                    "fold_b": int(right["fold_id"]),
                    "attention_cosine_similarity": (
                        float(np.dot(a, b) / denominator)
                        if denominator > 0
                        else float("nan")
                    ),
                    "off_tag_mass_abs_difference": abs(
                        float(left["off_tag_attention_mass"])
                        - float(right["off_tag_attention_mass"])
                    ),
                    "top_off_tag_agreement": (
                        float(left["top_off_tag_kc_id"] == right["top_off_tag_kc_id"])
                        if left["top_off_tag_kc_id"] is not None
                        and right["top_off_tag_kc_id"] is not None
                        else float("nan")
                    ),
                }
            )
    pairs = pd.DataFrame(pair_rows)
    if pairs.empty:
        return pairs
    rows: list[dict[str, Any]] = []
    for model_tag, group in pairs.groupby("model"):
        cosine = group["attention_cosine_similarity"].dropna()
        off_tag = group["off_tag_mass_abs_difference"].dropna()
        top = group["top_off_tag_agreement"].dropna()
        rows.append(
            {
                "model": model_tag,
                "n_item_fold_pairs": int(len(group)),
                "n_items": int(group["question_id"].nunique()),
                "attention_cosine_mean": float(cosine.mean()),
                "attention_cosine_median": float(cosine.median()),
                "attention_cosine_p05": float(cosine.quantile(0.05)),
                "off_tag_mass_abs_difference_mean": float(off_tag.mean()),
                "off_tag_mass_abs_difference_p95": float(off_tag.quantile(0.95)),
                "top_off_tag_agreement": float(top.mean()) if not top.empty else float("nan"),
                "n_top_off_tag_pairs": int(len(top)),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-tag", action="append", default=None)
    parser.add_argument("--max-folds", type=int)
    args = parser.parse_args()
    model_tags = args.model_tag or KC_ROUTING_MODELS
    question_kcs, names = load_kc_metadata(args.processed_dir)
    interactions, items, fold_items = build_kc_routing_audit(
        args.batch_dir, model_tags, question_kcs, names, args.max_folds,
    )
    if items.empty:
        raise ValueError("No compatible routing diagnostics found. Use --diagnostics full during evaluation.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    items.sort_values(
        ["model", "off_tag_attention_mass_mean"], ascending=[True, False]
    ).to_csv(args.output_dir / "kc_routing_audit.csv", index=False)
    routing_concentration_summary(interactions, items).to_csv(
        args.output_dir / "kc_routing_concentration.csv", index=False,
    )
    reproducibility = routing_reproducibility_summary(fold_items)
    if not reproducibility.empty:
        reproducibility.to_csv(
            args.output_dir / "kc_routing_reproducibility.csv", index=False,
        )


if __name__ == "__main__":
    main()
