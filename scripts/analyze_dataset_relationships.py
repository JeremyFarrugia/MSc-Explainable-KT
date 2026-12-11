"""Build exploratory KC-relationship and response-time dataset audits.

Selection for the displayed KC matrices is based on retained interaction
support, not the size or direction of a correlation.  Complete eligible pair
tables are saved so the shorter ranked table remains auditable.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd



ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "appendix_supplements" / "dataset_relationships"
DISPLAY_KCS = 12
MIN_STUDENT_KC_INTERACTIONS = 2
MIN_SHARED_STUDENTS = 25
MIN_KC_SUPPORT = 100

DATASETS = {
    "ASSISTments 2009": {
        "slug": "assist2009",
        "processed": ROOT / "processed",
        "runs": ROOT / "outputs" / "cv" / "ablations" / "initial-ablations",
    },
    "ASSISTments 2017": {
        "slug": "assist2017",
        "processed": ROOT / "processed" / "assist2017",
        "runs": (
            ROOT / "outputs" / "cv" / "ablations"
            / "assist2017-repetition-seed45"
        ),
    },
}
MODELS = {"M1": "M1_xkt_baseline", "A1": "A1_exkt_full"}


def retained_data(processed: Path) -> tuple[pd.DataFrame, dict[int, list[int]], dict[int, str]]:
    logs = pd.read_csv(processed / "student_logs.csv")
    logs = logs.sort_values(["student_id", "order_id"], kind="stable")
    logs = logs.groupby("student_id", sort=False, group_keys=False).tail(200).copy()
    questions = pd.read_csv(processed / "questions.csv")
    names_frame = pd.read_csv(processed / "kcs.csv")
    tags = {
        int(row.question_id): [
            int(value) for value in str(row.kc_ids).split("|")
            if value and value != "nan"
        ]
        for row in questions.itertuples(index=False)
    }
    names = dict(
        zip(names_frame["kc_id"].astype(int), names_frame["kc_name"].astype(str))
    )
    logs["kc_ids"] = logs["question_id"].map(tags)
    question_types = questions.set_index("question_id")["question_type"].fillna("missing")
    logs["question_type"] = logs["question_id"].map(question_types).fillna("missing")
    return logs, tags, names


def kc_support_and_cooccurrence(
    logs: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame]:
    support: Counter[int] = Counter()
    cooccurrence: Counter[tuple[int, int]] = Counter()
    for tags, count in logs["kc_ids"].value_counts().items():
        active = sorted(set(tags))
        for kc in active:
            support[kc] += int(count)
        for left_index, left in enumerate(active):
            for right in active[left_index + 1:]:
                cooccurrence[(left, right)] += int(count)
    ids = sorted(support)
    matrix = pd.DataFrame(0, index=ids, columns=ids, dtype=float)
    for kc, count in support.items():
        matrix.loc[kc, kc] = count
    for (left, right), count in cooccurrence.items():
        matrix.loc[left, right] = matrix.loc[right, left] = count
    return pd.Series(support, dtype=float).sort_index(), matrix


def behavioural_matrix(logs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    exploded = logs[["student_id", "correct", "kc_ids"]].explode("kc_ids")
    exploded = exploded.rename(columns={"kc_ids": "kc_id"}).dropna(subset=["kc_id"])
    exploded["kc_id"] = exploded["kc_id"].astype(int)
    grouped = exploded.groupby(["student_id", "kc_id"])["correct"].agg(["mean", "size"])
    grouped = grouped[grouped["size"] >= MIN_STUDENT_KC_INTERACTIONS].reset_index()
    overall = logs.groupby("student_id")["correct"].mean().rename("overall")
    grouped = grouped.join(overall, on="student_id")
    grouped["relative_correctness"] = grouped["mean"] - grouped["overall"]
    wide = grouped.pivot(index="student_id", columns="kc_id", values="relative_correctness")
    ranked = wide.rank(axis=0, method="average")
    correlation = ranked.corr(min_periods=MIN_SHARED_STUDENTS)
    shared = wide.notna().astype(int).T.dot(wide.notna().astype(int))
    return correlation, shared


def load_diagnostics(run_root: Path, run: str) -> list[dict]:
    records: list[dict] = []
    for path in sorted((run_root / run / "folds").glob("fold_*/diagnostics.pkl")):
        fold = int(path.parent.name.split("_")[-1])
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        for record in payload["records"]:
            copied = dict(record)
            copied["fold_id"] = fold
            records.append(copied)
    if not records:
        raise FileNotFoundError(f"No diagnostics beneath {run_root / run}.")
    return records


def fold_aggregated_mastery_correlation(
    records: list[dict], kc_ids: list[int]
) -> pd.DataFrame:
    weighted_z = np.zeros((len(kc_ids), len(kc_ids)), dtype=float)
    weights = np.zeros_like(weighted_z)
    for fold in sorted({int(record["fold_id"]) for record in records}):
        fold_records = [record for record in records if int(record["fold_id"]) == fold]
        profiles = []
        for record in fold_records:
            final_mastery = np.asarray(record["mastery_raw"])[-1].astype(float)
            relative_mastery = final_mastery - np.mean(final_mastery)
            profiles.append(relative_mastery[kc_ids])
        values = np.asarray(profiles, dtype=float)
        ranks = pd.DataFrame(values).rank(axis=0, method="average")
        corr = ranks.corr().to_numpy(dtype=float)
        weight = max(values.shape[0] - 3, 1)
        finite = np.isfinite(corr)
        weighted_z[finite] += np.arctanh(np.clip(corr[finite], -0.999999, 0.999999)) * weight
        weights[finite] += weight
    result = np.full_like(weighted_z, np.nan)
    valid = weights > 0
    result[valid] = np.tanh(weighted_z[valid] / weights[valid])
    np.fill_diagonal(result, 1.0)
    return pd.DataFrame(result, index=kc_ids, columns=kc_ids)


def pair_table(
    dataset: str,
    support: pd.Series,
    cooccurrence: pd.DataFrame,
    behaviour: pd.DataFrame,
    shared: pd.DataFrame,
    inferred: dict[str, pd.DataFrame],
    names: dict[int, str],
) -> pd.DataFrame:
    eligible = [int(kc) for kc in support[support >= MIN_KC_SUPPORT].index]
    rows = []
    for left_index, left in enumerate(eligible):
        for right in eligible[left_index + 1:]:
            behavioural = (
                float(behaviour.loc[left, right])
                if left in behaviour.index and right in behaviour.columns
                else float("nan")
            )
            shared_students = (
                int(shared.loc[left, right])
                if left in shared.index and right in shared.columns
                else 0
            )
            rows.append(
                {
                    "dataset": dataset,
                    "kc_left": left,
                    "kc_left_name": names.get(left, str(left)),
                    "kc_right": right,
                    "kc_right_name": names.get(right, str(right)),
                    "support_left": int(support[left]),
                    "support_right": int(support[right]),
                    "cooccurrence_interactions": int(cooccurrence.loc[left, right]),
                    "shared_students": shared_students,
                    "behavioural_spearman": behavioural,
                    "m1_mastery_spearman": float(inferred["M1"].loc[left, right]),
                    "a1_mastery_spearman": float(inferred["A1"].loc[left, right]),
                }
            )
    frame = pd.DataFrame(rows)
    valid = frame["behavioural_spearman"].notna() & (frame["shared_students"] > 3)
    clipped = frame.loc[valid, "behavioural_spearman"].clip(-0.999999, 0.999999)
    standard_error = 1.0 / np.sqrt(frame.loc[valid, "shared_students"] - 3)
    centre = np.arctanh(clipped)
    frame.loc[valid, "behavioural_ci_lower"] = np.tanh(centre - 1.96 * standard_error)
    frame.loc[valid, "behavioural_ci_upper"] = np.tanh(centre + 1.96 * standard_error)
    same_sign = (
        frame["behavioural_ci_lower"] * frame["behavioural_ci_upper"] > 0
    )
    frame["absolute_ci_bound"] = 0.0
    frame.loc[same_sign, "absolute_ci_bound"] = np.minimum(
        frame.loc[same_sign, "behavioural_ci_lower"].abs(),
        frame.loc[same_sign, "behavioural_ci_upper"].abs(),
    )
    return frame


def model_behaviour_alignment(pair_frame: pd.DataFrame) -> pd.DataFrame:
    """Summarise agreement without treating either representation as ground truth."""
    rows = []
    for dataset, dataset_pairs in pair_frame.groupby("dataset", sort=False):
        scopes = {
            "all eligible pairs": dataset_pairs,
            "zero expert-tag co-occurrence": dataset_pairs[
                dataset_pairs["cooccurrence_interactions"] == 0
            ],
        }
        for scope, scoped_pairs in scopes.items():
            for model, column in (
                ("M1", "m1_mastery_spearman"),
                ("A1", "a1_mastery_spearman"),
            ):
                valid = scoped_pairs[["behavioural_spearman", column]].dropna()
                rows.append(
                    {
                        "dataset": dataset,
                        "pair_scope": scope,
                        "model": model,
                        "n_pairs": len(valid),
                        "pair_rank_spearman": valid.corr(method="spearman").iloc[0, 1],
                        "sign_agreement": (
                            np.sign(valid["behavioural_spearman"])
                            == np.sign(valid[column])
                        ).mean(),
                        "mean_absolute_difference": (
                            valid["behavioural_spearman"] - valid[column]
                        ).abs().mean(),
                        "mean_absolute_behavioural_spearman": valid[
                            "behavioural_spearman"
                        ].abs().mean(),
                    }
                )
    return pd.DataFrame(rows)




def response_time_summary(dataset: str, logs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = logs[["student_id", "question_id", "correct", "response_time_ms"]].copy()
    frame["response_time_ms"] = pd.to_numeric(frame["response_time_ms"], errors="coerce")
    frame = frame[frame["response_time_ms"] > 0].copy()
    frame["seconds"] = frame["response_time_ms"] / 1000.0
    frame["log_seconds"] = np.log(frame["seconds"])
    item_median = frame.groupby("question_id")["log_seconds"].median()
    frame["item_relative_log_time"] = (
        frame["log_seconds"] - frame["question_id"].map(item_median)
    )
    frame["item_relative_ratio"] = np.exp(frame["item_relative_log_time"])
    frame["time_decile"] = pd.qcut(
        frame["item_relative_log_time"], q=10, labels=False, duplicates="drop"
    )
    summary = frame.groupby("time_decile", as_index=False).agg(
        interactions=("correct", "size"),
        correct_rate=("correct", "mean"),
        median_seconds=("seconds", "median"),
        median_item_relative_ratio=("item_relative_ratio", "median"),
    )
    summary.insert(0, "dataset", dataset)
    return frame, summary


def question_type_summary(dataset: str, logs: pd.DataFrame) -> pd.DataFrame:
    """Describe source-provided question types on the retained interactions."""
    base = logs.groupby("question_type", dropna=False).agg(
        interactions=("correct", "size"),
        items=("question_id", "nunique"),
        correct_rate=("correct", "mean"),
    )
    response_time = pd.to_numeric(logs["response_time_ms"], errors="coerce")
    timed = logs.loc[response_time > 0, ["question_type"]].copy()
    timed["response_time_seconds"] = response_time[response_time > 0] / 1000.0
    time_summary = timed.groupby("question_type", dropna=False).agg(
        valid_response_times=("response_time_seconds", "size"),
        mean_response_time_seconds=("response_time_seconds", "mean"),
        median_response_time_seconds=("response_time_seconds", "median"),
    )
    summary = base.join(time_summary, how="left").reset_index()
    summary.insert(0, "dataset", dataset)
    return summary.sort_values("interactions", ascending=False, kind="stable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    for paths in DATASETS.values():
        slug = paths["slug"]
        parser.add_argument(f"--{slug}-processed", type=Path, default=paths["processed"])
        parser.add_argument(f"--{slug}-batch", type=Path, default=paths["runs"])
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    all_pairs = []
    selected_rows = []
    rt_summaries = []
    question_type_summaries = []
    metadata = {
        "display_kcs": DISPLAY_KCS,
        "display_selection": "highest retained interaction support",
        "minimum_student_kc_interactions": MIN_STUDENT_KC_INTERACTIONS,
        "minimum_shared_students": MIN_SHARED_STUDENTS,
        "minimum_kc_support_for_pair_table": MIN_KC_SUPPORT,
        "mastery_snapshot": (
            "final retained interaction after subtracting each learner's mean "
            "KC mastery; fold-wise Spearman combined by Fisher z"
        ),
    }

    for dataset, paths in DATASETS.items():
        slug = paths["slug"]
        logs, _, names = retained_data(getattr(args, f"{slug}_processed"))
        support, cooccurrence = kc_support_and_cooccurrence(logs)
        behaviour, shared = behavioural_matrix(logs)
        eligible_ids = [int(kc) for kc in support[support >= MIN_KC_SUPPORT].index]
        records = {
            model: load_diagnostics(getattr(args, f"{slug}_batch"), run)
            for model, run in MODELS.items()
        }
        inferred = {
            model: fold_aggregated_mastery_correlation(model_records, eligible_ids)
            for model, model_records in records.items()
        }
        pairs = pair_table(
            dataset, support, cooccurrence, behaviour, shared, inferred, names
        )
        all_pairs.append(pairs)
        notable = pairs[
            (pairs["cooccurrence_interactions"] == 0)
            & (pairs["shared_students"] >= MIN_SHARED_STUDENTS)
            & pairs["behavioural_spearman"].notna()
        ].copy()
        selected_rows.append(
            notable.sort_values(
                ["absolute_ci_bound", "shared_students"],
                ascending=[False, False], kind="stable",
            ).head(10)
        )

        selected = [int(kc) for kc in support.sort_values(ascending=False).head(DISPLAY_KCS).index]
        pd.DataFrame(
            {
                "dataset": dataset,
                "kc_id": selected,
                "kc_name": [names.get(kc, str(kc)) for kc in selected],
                "retained_interaction_support": [int(support[kc]) for kc in selected],
            }
        ).to_csv(output_dir / f"displayed_kcs_{paths['slug']}.csv", index=False)

        _, rt_summary = response_time_summary(dataset, logs)
        rt_summaries.append(rt_summary)
        type_summary = question_type_summary(dataset, logs)
        question_type_summaries.append(type_summary)
        type_summary.to_csv(
            output_dir / f"question_type_summary_{paths['slug']}.csv", index=False
        )

    pair_frame = pd.concat(all_pairs, ignore_index=True)
    pair_frame.to_csv(output_dir / "kc_pair_relationships.csv", index=False)
    model_behaviour_alignment(pair_frame).to_csv(
        output_dir / "model_behaviour_alignment.csv", index=False
    )
    pd.concat(selected_rows, ignore_index=True).to_csv(
        output_dir / "notable_zero_cooccurrence_pairs.csv", index=False
    )
    rt_summary_frame = pd.concat(rt_summaries, ignore_index=True)
    rt_summary_frame.to_csv(output_dir / "response_time_correctness_by_decile.csv", index=False)
    pd.concat(question_type_summaries, ignore_index=True).to_csv(
        output_dir / "question_type_summary.csv", index=False
    )
    (output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Wrote dataset relationship audit to {output_dir}")


if __name__ == "__main__":
    main()
