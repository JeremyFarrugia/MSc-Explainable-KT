"""Analyse the matched M1/A1/A23/A24 forgetting comparison.

The script is intentionally post-hoc: it reads completed five-fold ablation
artifacts and never trains or mutates a checkpoint.  It produces fold-level
performance and forgetting summaries plus procedurally selected median- and
maximum-length learner trajectories.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch



ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BATCH = ROOT / "outputs" / "cv" / "ablations" / "initial-ablations"
DEFAULT_OUTPUT = ROOT / "outputs" / "cv" / "forgetting_gate_analysis"
DEFAULT_RUNS = (
    "M1=M1_xkt_baseline",
    "A1=A1_exkt_full",
    "A23=A23_rpe_forgetting_detached",
    "A24=A24_rpe_forgetting_correctness",
)
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare global and RPE-conditioned forgetting ablations."
    )
    parser.add_argument("--batch-dir", type=Path, default=DEFAULT_BATCH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--run", action="append", default=None, metavar="LABEL=TAG_OR_PATH",
        help="Repeat to override the default M1/A1/A23/A24 comparison.",
    )
    parser.add_argument(
        "--processed-dir", type=Path, default=ROOT / "processed",
        help="Used to attach KC names to the selected learner examples.",
    )
    return parser.parse_args()


def resolve_runs(specs: list[str], batch_dir: Path) -> dict[str, Path]:
    runs: dict[str, Path] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Expected LABEL=TAG_OR_PATH, got {spec!r}.")
        label, raw = (part.strip() for part in spec.split("=", 1))
        path = Path(raw)
        if not path.is_absolute():
            path = batch_dir / path
        path = path.resolve()
        if not (path / "summary_metrics.json").exists():
            raise FileNotFoundError(f"Incomplete or missing ablation run: {path}")
        runs[label] = path
    return runs


def fold_id(path: Path) -> int:
    match = re.search(r"fold_(\d+)", str(path))
    if not match:
        raise ValueError(f"Could not infer fold from {path}.")
    return int(match.group(1))


def load_records(run_dir: Path) -> dict[tuple[int, int], dict]:
    records: dict[tuple[int, int], dict] = {}
    for path in sorted(run_dir.glob("folds/fold_*/diagnostics.pkl")):
        fold = fold_id(path)
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        for index, record in enumerate(payload["records"]):
            # Legacy A1/M1 diagnostics predate explicit student IDs but preserve
            # the same deterministic held-out loader order. Prefer student_idx
            # so old and newly generated records remain joinable.
            student = int(record.get("student_idx", record.get("student_id", index)))
            records[(fold, student)] = record
    if not records:
        raise RuntimeError(f"No full diagnostics found beneath {run_dir}.")
    return records


def checkpoint_gamma(run_dir: Path, fold: int) -> float:
    path = run_dir / "folds" / f"fold_{fold}" / "checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["model"]
    if "kmp.gamma" not in state:
        return float("nan")
    return float(state["kmp.gamma"].detach().cpu())


def performance_table(runs: dict[str, Path]) -> pd.DataFrame:
    rows = []
    metrics = ("auc_global", "auc_macro", "brier", "loss", "rt_mse")
    for label, run_dir in runs.items():
        summary = json.loads((run_dir / "summary_metrics.json").read_text())
        for fold in summary["folds"]:
            test = fold["test_metrics"]
            row = {"run": label, "fold": int(fold["fold_id"])}
            row.update({metric: test.get(metric) for metric in metrics})
            rows.append(row)
    return pd.DataFrame(rows)


def interaction_table(
    label: str, run_dir: Path, records: dict[tuple[int, int], dict]
) -> pd.DataFrame:
    rows = []
    folds_requiring_gamma = {
        fold for (fold, _), record in records.items()
        if "forget_coefficient" not in record
    }
    gamma_by_fold = {
        fold: checkpoint_gamma(run_dir, fold)
        for fold in sorted(folds_requiring_gamma)
    }
    for (fold, student), record in records.items():
        length = int(record["seq_len"])
        actual = np.asarray(record["actual_response"][:length], dtype=float)
        previous = np.concatenate(([np.nan], actual[:-1]))
        if "previous_response" in record:
            previous = np.asarray(record["previous_response"][:length], dtype=float)
            previous[0] = np.nan
        coefficient_source = (
            record["forget_coefficient"]
            if "forget_coefficient" in record
            else np.full(length, gamma_by_fold[fold], dtype=float)
        )
        coefficient = np.asarray(coefficient_source[:length], dtype=float)
        update_norm = np.asarray(
            record.get("forget_update_norm", np.full(length, np.nan))[:length],
            dtype=float,
        )
        update_ratio = np.asarray(
            record.get("forget_update_ratio", np.full(length, np.nan))[:length],
            dtype=float,
        )
        previous_rt = np.asarray(
            record.get("previous_rt", np.full(length, np.nan))[:length], dtype=float
        )
        for t in range(1, length):
            rows.append(
                {
                    "run": label,
                    "fold": fold,
                    "student_idx": student,
                    "interaction": t + 1,
                    "previous_response": previous[t],
                    "previous_rt": previous_rt[t],
                    "forget_coefficient": coefficient[t],
                    "forget_update_norm": update_norm[t],
                    "forget_update_ratio": update_ratio[t],
                }
            )
    return pd.DataFrame(rows)


def summarise_forgetting(interactions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (run, fold), frame in interactions.groupby(["run", "fold"], sort=False):
        coefficient = frame["forget_coefficient"].dropna()
        after_correct = frame.loc[
            frame["previous_response"] == 1, "forget_coefficient"
        ].dropna()
        after_incorrect = frame.loc[
            frame["previous_response"] == 0, "forget_coefficient"
        ].dropna()
        ratio = frame["forget_update_ratio"].dropna()
        rows.append(
            {
                "run": run,
                "fold": fold,
                "n_interactions": len(coefficient),
                "coefficient_mean": coefficient.mean(),
                "coefficient_std": coefficient.std(ddof=0),
                "coefficient_median": coefficient.median(),
                "coefficient_p95": coefficient.quantile(0.95),
                "coefficient_max": coefficient.max(),
                "coefficient_gt_0_90": (coefficient > 0.90).mean(),
                "coefficient_lt_0_10": (coefficient < 0.10).mean(),
                "coefficient_after_correct": after_correct.mean(),
                "coefficient_after_incorrect": after_incorrect.mean(),
                "incorrect_minus_correct": (
                    after_incorrect.mean() - after_correct.mean()
                ),
                "forget_update_ratio_mean": ratio.mean(),
                "forget_update_ratio_p95": ratio.quantile(0.95),
                "forget_update_ratio_max": ratio.max(),
            }
        )
    return pd.DataFrame(rows)


def summarise_error_streaks(interactions: pd.DataFrame) -> pd.DataFrame:
    """Summarise gates after zero, one, two, or at least three prior errors."""
    frame = interactions.sort_values(
        ["run", "fold", "student_idx", "interaction"], kind="stable"
    ).copy()
    streak_values = np.zeros(len(frame), dtype=int)
    position = 0
    for _, learner in frame.groupby(["run", "fold", "student_idx"], sort=False):
        streak = 0
        for previous_response in learner["previous_response"]:
            streak = streak + 1 if previous_response == 0 else 0
            streak_values[position] = min(streak, 3)
            position += 1
    frame["previous_incorrect_streak"] = streak_values
    dynamic = frame[frame["run"].isin(["A23", "A24"])]
    summary = dynamic.groupby(
        ["run", "previous_incorrect_streak"], as_index=False, sort=False
    ).agg(
        interactions=("forget_coefficient", "size"),
        coefficient_mean=("forget_coefficient", "mean"),
        coefficient_median=("forget_coefficient", "median"),
        coefficient_p95=("forget_coefficient", lambda values: values.quantile(0.95)),
        coefficient_gt_0_90=("forget_coefficient", lambda values: (values > 0.90).mean()),
    )
    summary["streak_label"] = summary["previous_incorrect_streak"].map(
        {0: "none (previous response correct)", 1: "one", 2: "two", 3: "three or more"}
    )
    return summary


def kc_names(processed_dir: Path) -> dict[int, str]:
    path = processed_dir / "kcs.csv"
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    return dict(zip(frame["kc_id"].astype(int), frame["kc_name"].astype(str)))


def question_tags(processed_dir: Path) -> dict[int, set[int]]:
    path = processed_dir / "questions.csv"
    if not path.exists():
        return {}
    frame = pd.read_csv(path, usecols=["question_id", "kc_ids"])
    tags: dict[int, set[int]] = {}
    for row in frame.itertuples(index=False):
        raw = "" if pd.isna(row.kc_ids) else str(row.kc_ids)
        tags[int(row.question_id)] = {
            int(value) for value in raw.split("|") if value.strip()
        }
    return tags


def choose_trajectories(
    records: dict[str, dict[tuple[int, int], dict]]
) -> dict[str, dict]:
    common = sorted(set.intersection(*(set(value) for value in records.values())))
    candidates = []
    for key in common:
        length = min(int(records[label][key]["seq_len"]) for label in records)
        actual = np.asarray(records["A1"][key]["actual_response"][:length], dtype=float)
        if length < 10 or np.unique(actual).size < 2:
            continue
        a1 = np.asarray(records["A1"][key]["pred_response"][:length], dtype=float)
        a24 = np.asarray(records["A24"][key]["pred_response"][:length], dtype=float)
        candidates.append(
            {
                "key": key,
                "sequence_length": length,
                "mae_gap_a24_minus_a1": np.mean(np.abs(a24 - actual))
                - np.mean(np.abs(a1 - actual)),
            }
        )
    frame = pd.DataFrame(candidates)
    if frame.empty:
        raise RuntimeError("No eligible learners are shared by all four runs.")

    def select(subset: pd.DataFrame) -> dict:
        median_gap = subset["mae_gap_a24_minus_a1"].median()
        choice = subset.iloc[
            (subset["mae_gap_a24_minus_a1"] - median_gap).abs().argmin()
        ]
        return choice.to_dict()

    median_length = frame["sequence_length"].median()
    distance = (frame["sequence_length"] - median_length).abs()
    median_pool = frame[distance == distance.min()]
    maximum_pool = frame[frame["sequence_length"] == frame["sequence_length"].max()]
    return {"median": select(median_pool), "maximum": select(maximum_pool)}


def trajectory_metadata(
    choice: dict,
    records: dict[str, dict[tuple[int, int], dict]],
    names: dict[int, str],
    tags: dict[int, set[int]],
) -> dict:
    key = tuple(choice["key"])
    fold = int(key[0])
    length = int(choice["sequence_length"])
    alpha = np.asarray(records["A1"][key]["alpha"][:length], dtype=float)
    selected_kc = int(np.argmax((alpha > 0).sum(axis=0)))
    selected_name = names.get(selected_kc, f"KC {selected_kc}")
    question_ids = np.asarray(records["A1"][key]["q_ids"][:length], dtype=int)
    assessed = np.asarray(
        [selected_kc in tags.get(int(question_id), set()) for question_id in question_ids]
    )

    return {
        "fold": fold,
        "student_idx": int(key[1]),
        "sequence_length": length,
        "mae_gap_a24_minus_a1": float(choice["mae_gap_a24_minus_a1"]),
        "selected_kc_id": selected_kc,
        "selected_kc_name": selected_name,
        "selected_kc_assessed_interactions": int(assessed.sum()),
    }


def main() -> None:
    args = parse_args()
    batch_dir = args.batch_dir.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    runs = resolve_runs(args.run or list(DEFAULT_RUNS), batch_dir)
    required = {"M1", "A1", "A23", "A24"}
    if set(runs) != required:
        raise ValueError(f"Forgetting comparison requires labels {sorted(required)}.")

    performance = performance_table(runs)
    performance.to_csv(output / "forgetting_performance_by_fold.csv", index=False)

    records = {label: load_records(path) for label, path in runs.items()}
    interaction_frames = [
        interaction_table(label, runs[label], records[label]) for label in runs
    ]
    interactions = pd.concat(interaction_frames, ignore_index=True)
    interactions.to_csv(output / "forgetting_interactions.csv.gz", index=False)
    summarise_error_streaks(interactions).to_csv(
        output / "forgetting_by_error_streak.csv", index=False
    )
    summary = summarise_forgetting(interactions)
    summary.to_csv(output / "forgetting_summary_by_fold.csv", index=False)
    pooled = summary.groupby("run", sort=False).mean(numeric_only=True).reset_index()
    pooled.to_csv(output / "forgetting_summary_across_folds.csv", index=False)

    selections = choose_trajectories(records)
    names = kc_names(args.processed_dir.resolve())
    tags = question_tags(args.processed_dir.resolve())
    selection_metadata = {
        name: trajectory_metadata(choice, records, names, tags)
        for name, choice in selections.items()
    }
    (output / "trajectory_selections.json").write_text(
        json.dumps(selection_metadata, indent=2), encoding="utf-8"
    )
    print(f"Wrote forgetting-gate analysis to {output}")


if __name__ == "__main__":
    main()
