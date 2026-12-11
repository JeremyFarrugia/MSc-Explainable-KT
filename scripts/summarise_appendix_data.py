"""Generate the numerical supplementary results (no figures)."""

from __future__ import annotations

import argparse
import json
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd



ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "appendix_supplements"
DATASETS = {
    "ASSISTments 2009": {
        "processed": ROOT / "processed",
        "runs": ROOT / "outputs" / "cv" / "ablations" / "initial-ablations",
    },
    "ASSISTments 2017": {
        "processed": ROOT / "processed" / "assist2017",
        # The original fetched 2017 batch retains summary metrics but not the
        # per-interaction M1 fold diagnostics.  The matched seed-45 repetition
        # retains diagnostics for both principal models.
        "runs": ROOT / "outputs" / "cv" / "ablations" / "assist2017-repetition-seed45",
    },
}

MODELS = {
    "M1": "M1_xkt_baseline",
    "A1": "A1_exkt_full",
}


def _read_question_tags(processed: Path) -> tuple[dict[int, list[int]], dict[int, str]]:
    questions = pd.read_csv(processed / "questions.csv")
    kcs = pd.read_csv(processed / "kcs.csv")
    tags: dict[int, list[int]] = {}
    for row in questions.itertuples(index=False):
        raw = str(row.kc_ids)
        tags[int(row.question_id)] = [
            int(value) for value in raw.split("|") if value and value != "nan"
        ]
    names = dict(zip(kcs["kc_id"].astype(int), kcs["kc_name"].astype(str)))
    return tags, names


def _load_diagnostics(run_root: Path, model_dir: str) -> list[dict]:
    records: list[dict] = []
    for path in sorted((run_root / model_dir / "folds").glob("fold_*/diagnostics.pkl")):
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        fold = int(path.parent.name.split("_")[-1])
        for record in payload["records"]:
            copied = dict(record)
            copied["fold_id"] = fold
            records.append(copied)
    if not records:
        raise FileNotFoundError(f"No diagnostics found for {run_root / model_dir}")
    return records


def build_synthetic_summary() -> pd.DataFrame:
    source = (
        ROOT
        / "outputs"
        / "synthetic5"
        / "runs"
        / "synthetic5-mechanisms-v1"
        / "interpretability_recovery.csv"
    )
    frame = pd.read_csv(source)
    metrics = [
        "auc_global",
        "difficulty_spearman",
        "difficulty_within_kc_spearman_macro",
        "item_discrimination_mean",
        "item_discrimination_mae_from_true_1",
        "guess_mean",
        "guess_mae_from_true_0_25",
        "routing_true_kc_mass_mean",
        "routing_top1_accuracy",
        "mastery_update_specificity_ratio",
    ]
    grouped = frame.groupby(["ablation_id", "model"], sort=False)[metrics].agg(
        ["mean", "std"]
    )
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    summary = grouped.reset_index()
    summary.to_csv(OUT / "synthetic5_complete_summary.csv", index=False)
    return summary


def build_dataset_summary() -> pd.DataFrame:
    rows: list[dict] = []
    for dataset, paths in DATASETS.items():
        processed = paths["processed"]
        logs = pd.read_csv(processed / "student_logs.csv")
        logs = logs.sort_values(["student_id", "order_id"], kind="stable")
        logs = logs.groupby("student_id", sort=False, group_keys=False).tail(200)
        tags, _ = _read_question_tags(processed)

        sequence_lengths = logs.groupby("student_id").size()
        student_correctness = logs.groupby("student_id")["correct"].mean()
        item_support = logs.groupby("question_id").size()
        kc_support: Counter[int] = Counter()
        for question_id, count in logs["question_id"].value_counts().items():
            for kc_id in tags.get(int(question_id), []):
                kc_support[kc_id] += int(count)
        kc_values = np.asarray(list(kc_support.values()), dtype=float)
        rt = pd.to_numeric(logs["response_time_ms"], errors="coerce")
        observed_rt = rt[rt > 0]
        used_questions = logs["question_id"].drop_duplicates().astype(int)
        tag_counts = np.asarray(
            [len(tags.get(int(question_id), [])) for question_id in used_questions],
            dtype=float,
        )

        rows.append(
            {
                "dataset": dataset,
                "students": int(sequence_lengths.size),
                "interactions": int(len(logs)),
                "items": int(logs["question_id"].nunique()),
                "kcs": int(len(kc_support)),
                "sequence_median": float(sequence_lengths.median()),
                "sequence_p95": float(sequence_lengths.quantile(0.95)),
                "sequence_max": int(sequence_lengths.max()),
                "correct_rate": float(logs["correct"].mean()),
                "student_correctness_sd": float(student_correctness.std()),
                "rt_missing_or_zero_rate": float((rt.isna() | (rt <= 0)).mean()),
                "rt_median_seconds": float(observed_rt.median() / 1000),
                "rt_p95_seconds": float(observed_rt.quantile(0.95) / 1000),
                "item_support_median": float(item_support.median()),
                "item_support_p95": float(item_support.quantile(0.95)),
                "kc_support_median": float(np.median(kc_values)),
                "kc_support_p95": float(np.quantile(kc_values, 0.95)),
                "tags_per_item_mean": float(np.mean(tag_counts)),
                "tags_per_item_max": int(np.max(tag_counts)),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "dataset_characteristics.csv", index=False)

    return summary


def _records_by_student(records: list[dict]) -> dict[tuple[int, int], dict]:
    return {(int(record["fold_id"]), int(record["student_idx"])): record for record in records}


def _normalised_active_relevance(
    alpha: np.ndarray, question_ids: np.ndarray, tags: dict[int, list[int]]
) -> np.ndarray:
    result = np.full_like(alpha, np.nan, dtype=float)
    for step, question_id in enumerate(question_ids):
        active = tags.get(int(question_id), [])
        if not active:
            continue
        values = np.asarray(alpha[step, active], dtype=float)
        total = float(values.sum())
        if np.isfinite(total) and total > 0:
            result[step, active] = values / total
    return result


def build_learner_examples() -> dict[str, dict]:
    dataset = "ASSISTments 2009"
    paths = DATASETS[dataset]
    tags, kc_names = _read_question_tags(paths["processed"])
    records = {
        label: _records_by_student(_load_diagnostics(paths["runs"], model_dir))
        for label, model_dir in MODELS.items()
    }
    common = sorted(set(records["M1"]) & set(records["A1"]))
    candidates: list[dict] = []
    for key in common:
        m1, a1 = records["M1"][key], records["A1"][key]
        length = min(int(m1["seq_len"]), int(a1["seq_len"]))
        actual = np.asarray(a1["actual_response"][:length], dtype=float)
        if length < 10 or np.unique(actual).size < 2:
            continue
        m1_mae = float(np.mean(np.abs(np.asarray(m1["pred_response"][:length]) - actual)))
        a1_mae = float(np.mean(np.abs(np.asarray(a1["pred_response"][:length]) - actual)))
        candidates.append(
            {
                "key": key,
                "sequence_length": length,
                "mae_gap_a1_minus_m1": a1_mae - m1_mae,
                "m1_mae": m1_mae,
                "a1_mae": a1_mae,
            }
        )
    candidate_frame = pd.DataFrame(candidates)

    median_length = float(candidate_frame["sequence_length"].median())
    candidate_frame["length_distance"] = (
        candidate_frame["sequence_length"] - median_length
    ).abs()
    median_candidates = candidate_frame[
        candidate_frame["length_distance"] == candidate_frame["length_distance"].min()
    ].copy()
    median_gap = float(median_candidates["mae_gap_a1_minus_m1"].median())
    median_candidates["selection_distance"] = (
        median_candidates["mae_gap_a1_minus_m1"] - median_gap
    ).abs()
    median_choice = median_candidates.sort_values(
        ["selection_distance", "key"], kind="stable"
    ).iloc[0]

    maximum_length = int(candidate_frame["sequence_length"].max())
    maximum_candidates = candidate_frame[
        candidate_frame["sequence_length"] == maximum_length
    ].copy()
    maximum_gap = float(maximum_candidates["mae_gap_a1_minus_m1"].median())
    maximum_candidates["selection_distance"] = (
        maximum_candidates["mae_gap_a1_minus_m1"] - maximum_gap
    ).abs()
    maximum_choice = maximum_candidates.sort_values(
        ["selection_distance", "key"], kind="stable"
    ).iloc[0]

    def selection_row(chosen: pd.Series, rule: str) -> dict:
        key = tuple(chosen["key"])
        m1, a1 = records["M1"][key], records["A1"][key]
        length = int(chosen["sequence_length"])
        q_ids = np.asarray(a1["q_ids"][:length], dtype=int)
        kc_frequency: Counter[int] = Counter()
        multi_tag_kc_frequency: Counter[int] = Counter()
        for question_id in q_ids:
            active_tags = tags.get(int(question_id), [])
            kc_frequency.update(active_tags)
            if len(active_tags) > 1:
                multi_tag_kc_frequency.update(active_tags)
        ranking_source = multi_tag_kc_frequency or kc_frequency
        ranked_kcs = sorted(
            ranking_source.items(), key=lambda pair: (-pair[1], pair[0])
        )
        named_kcs = [
            pair for pair in ranked_kcs
            if not re.fullmatch(
                r"skill_\d+", kc_names.get(pair[0], ""), flags=re.IGNORECASE
            )
        ]
        selected_kc, selected_count = (named_kcs or ranked_kcs)[0]

        return {
            "dataset": dataset,
            "fold_id": int(key[0]),
            "student_idx": int(key[1]),
            "sequence_length": length,
            "m1_mae": float(chosen["m1_mae"]),
            "a1_mae": float(chosen["a1_mae"]),
            "mae_gap_a1_minus_m1": float(chosen["mae_gap_a1_minus_m1"]),
            "selection_distance": float(chosen["selection_distance"]),
            "selected_kc_id": int(selected_kc),
            "selected_kc_name": kc_names.get(selected_kc, str(selected_kc)),
            "selected_kc_occurrences": int(selected_count),
            "selection_rule": rule,
        }

    selections = {
        "median": selection_row(
            median_choice,
            "Eligible learner nearest the median retained sequence length and "
            "median A1-minus-M1 mean-absolute prediction-error difference; "
            "display the most frequent non-placeholder named KC among its "
            "multi-tag interactions.",
        ),
        "maximum": selection_row(
            maximum_choice,
            "Eligible maximum-length learner nearest the median A1-minus-M1 "
            "mean-absolute prediction-error difference among maximum-length "
            "learners; display the most frequent non-placeholder named KC "
            "among its multi-tag interactions.",
        ),
    }
    (OUT / "learner_example_selections.json").write_text(
        json.dumps(selections, indent=2), encoding="utf-8"
    )
    return selections


def build_perturbation_example() -> pd.DataFrame:
    source = (
        ROOT
        / "outputs"
        / "cv"
        / "sequence_perturbations"
        / "assist2009-expanded-stability-combined"
        / "perturbation_details.csv"
    )
    frame = pd.read_csv(source)
    interventions = [
        "response_lag_1",
        "response_lag_5",
        "response_lag_10",
        "response_lag_random",
    ]
    subset = frame[frame["intervention"].isin(interventions)].copy()
    key_cols = ["fold_id", "student_id", "step"]
    counts = subset.groupby(key_cols)[["model_tag", "intervention"]].apply(
        lambda group: group.drop_duplicates().shape[0]
    )
    eligible_keys = counts[counts == 8].index
    eligible = subset.set_index(key_cols).loc[eligible_keys].reset_index()
    lag_one = eligible[
        (eligible["model_tag"] == "A1_exkt_full")
        & (eligible["intervention"] == "response_lag_1")
    ].copy()
    target = float(lag_one["abs_probability_change"].median())
    lag_one["selection_distance"] = (lag_one["abs_probability_change"] - target).abs()
    chosen = lag_one.sort_values(
        ["selection_distance", "fold_id", "student_id", "step"], kind="stable"
    ).iloc[0]
    key = tuple(chosen[column] for column in key_cols)
    selected = eligible[
        (eligible["fold_id"] == key[0])
        & (eligible["student_id"] == key[1])
        & (eligible["step"] == key[2])
    ].copy()
    order = {name: position for position, name in enumerate(interventions)}
    selected["intervention_order"] = selected["intervention"].map(order)
    selected = selected.sort_values(["intervention_order", "model_tag"])
    selected.to_csv(OUT / "history_intervention_example.csv", index=False)

    return selected


def build_selective_perception_audit(min_item_support: int = 10) -> pd.DataFrame:
    pair_rows: list[dict] = []
    item_rows: list[dict] = []
    for dataset, paths in DATASETS.items():
        tags, _ = _read_question_tags(paths["processed"])
        for model_label, model_dir in MODELS.items():
            pair_values: defaultdict[tuple[int, int, int], list[float]] = defaultdict(list)
            item_top_tags: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
            item_students: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
            for record in _load_diagnostics(paths["runs"], model_dir):
                length = int(record["seq_len"])
                q_ids = np.asarray(record["q_ids"][:length], dtype=int)
                alpha = np.asarray(record["alpha"][:length], dtype=float)
                normalised = _normalised_active_relevance(alpha, q_ids, tags)
                fold_id = int(record["fold_id"])
                student_id = int(record["student_idx"])
                for step, question_id in enumerate(q_ids):
                    active = tags.get(int(question_id), [])
                    if len(active) < 2:
                        continue
                    values = normalised[step, active]
                    if not np.all(np.isfinite(values)):
                        continue
                    item_key = (fold_id, int(question_id))
                    item_students[item_key].add(student_id)
                    top_kc = active[int(np.argmax(values))]
                    item_top_tags[item_key].append(top_kc)
                    for kc_id, value in zip(active, values):
                        pair_values[(fold_id, int(question_id), int(kc_id))].append(float(value))

            eligible_item_folds = {
                item_key for item_key, students in item_students.items()
                if len(students) >= min_item_support
            }
            for (fold_id, item, kc_id), values in pair_values.items():
                if (fold_id, item) not in eligible_item_folds:
                    continue
                pair_rows.append(
                    {
                        "dataset": dataset,
                        "model": model_label,
                        "fold_id": fold_id,
                        "question_id": item,
                        "kc_id": kc_id,
                        "n_interactions": len(values),
                        "within_item_sd": float(np.std(values, ddof=1)),
                        "within_item_range": float(np.max(values) - np.min(values)),
                        "mean_relevance": float(np.mean(values)),
                    }
                )
            for fold_id, item in sorted(eligible_item_folds):
                item_key = (fold_id, item)
                top_counts = Counter(item_top_tags[item_key])
                modal_count = max(top_counts.values())
                total = sum(top_counts.values())
                item_rows.append(
                    {
                        "dataset": dataset,
                        "model": model_label,
                        "fold_id": fold_id,
                        "question_id": item,
                        "n_students": len(item_students[item_key]),
                        "n_top_tags": len(top_counts),
                        "modal_top_tag_share": modal_count / total,
                        "top_tag_changed": int(len(top_counts) > 1),
                    }
                )

    pairs = pd.DataFrame(pair_rows)
    items = pd.DataFrame(item_rows)
    pairs.to_csv(OUT / "selective_perception_item_kc_variability.csv", index=False)
    items.to_csv(OUT / "selective_perception_item_top_tag_variability.csv", index=False)
    summary_rows: list[dict] = []
    for (dataset, model), group in pairs.groupby(["dataset", "model"], sort=False):
        item_group = items[(items["dataset"] == dataset) & (items["model"] == model)]
        summary_rows.append(
            {
                "dataset": dataset,
                "model": model,
                "eligible_multi_tag_items": int(item_group["question_id"].nunique()),
                "eligible_item_fold_units": int(len(item_group)),
                "eligible_item_fold_kc_pairs": int(len(group)),
                "within_item_sd_median": float(group["within_item_sd"].median()),
                "within_item_sd_p95": float(group["within_item_sd"].quantile(0.95)),
                "within_item_sd_max": float(group["within_item_sd"].max()),
                "modal_top_tag_share_median": float(item_group["modal_top_tag_share"].median()),
                "items_with_top_tag_change_rate": float(item_group["top_tag_changed"].mean()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "selective_perception_summary.csv", index=False)

    return summary


def main() -> None:
    global OUT
    commands = {
        "synthetic": build_synthetic_summary,
        "datasets": build_dataset_summary,
        "learners": build_learner_examples,
        "history": build_perturbation_example,
        "perception": build_selective_perception_audit,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=list(commands), default=list(commands))
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        commands[name]()
    print(f"Numerical appendix summaries written to {OUT}")


if __name__ == "__main__":
    main()
