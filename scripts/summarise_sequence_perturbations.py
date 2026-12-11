#!/usr/bin/env python
"""Combine matched sequence audits without treating edits as independent learners."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_sequence_perturbations import paired_model_summary, summarise


def student_paired_summary(details: pd.DataFrame, model_tags: list[str]) -> pd.DataFrame:
    """Average matched response edits within each student before comparing fits."""
    response = details[details["input_name"] == "response"].copy()
    paired = response.pivot_table(
        index=["fold_id", "student_id", "case_id", "intervention"],
        columns="model_tag",
        values="abs_probability_change",
        aggfunc="first",
    ).dropna(subset=model_tags)
    if paired.empty:
        raise ValueError("No matched response interventions were found")
    paired["candidate_minus_reference"] = paired[model_tags[0]] - paired[model_tags[1]]
    students = paired.groupby(level=["fold_id", "student_id", "intervention"])[
        [*model_tags, "candidate_minus_reference"]
    ].mean().reset_index()
    students["candidate_less_sensitive"] = (
        students["candidate_minus_reference"] < 0.0
    ).astype(int)
    return students


def fold_paired_summary(students: pd.DataFrame) -> pd.DataFrame:
    return (
        students.groupby(["fold_id", "intervention"])
        .agg(
            n_students=("student_id", "nunique"),
            mean_student_difference=("candidate_minus_reference", "mean"),
            median_student_difference=("candidate_minus_reference", "median"),
            fraction_students_candidate_less_sensitive=("candidate_less_sensitive", "mean"),
        )
        .reset_index()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    payloads = []
    frames = []
    for directory in args.audit_dir:
        with (directory / "audit.json").open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        frame = pd.read_csv(directory / "perturbation_details.csv")
        if int(frame["fold_id"].nunique()) != 1 or int(frame["fold_id"].iloc[0]) != int(payload["fold_id"]):
            raise ValueError(f"{directory}: fold metadata and rows disagree")
        payloads.append(payload)
        frames.append(frame)

    baseline = payloads[0]
    fold_ids = [int(payload["fold_id"]) for payload in payloads]
    if len(set(fold_ids)) != len(fold_ids):
        raise ValueError("Each audit directory must represent a distinct fold")
    comparable = (
        "dataset", "model_tags", "response_lags", "response_budgets",
        "budget_repetitions", "rt_deltas_normalised_units", "max_timesteps",
    )
    for payload in payloads[1:]:
        if any(payload.get(key) != baseline.get(key) for key in comparable):
            raise ValueError("Audit interventions, models, or datasets are not matched")
        if payload["student_sampling"]["mode"] != baseline["student_sampling"]["mode"]:
            raise ValueError("Cannot mix student-sampling schemes")
    details = pd.concat(frames, ignore_index=True)
    if details.duplicated(["case_id", "model_tag"]).any():
        raise ValueError("Duplicate model/intervention cases across audits")
    model_tags = list(baseline["model_tags"])
    students = student_paired_summary(details, model_tags)
    folds = fold_paired_summary(students)

    args.out.mkdir(parents=True, exist_ok=True)
    details.to_csv(args.out / "perturbation_details.csv", index=False)
    summarise(details).to_csv(args.out / "perturbation_summary.csv", index=False)
    paired_model_summary(details).to_csv(args.out / "paired_case_comparison.csv", index=False)
    students.to_csv(args.out / "student_paired_comparison.csv", index=False)
    folds.to_csv(args.out / "fold_paired_comparison.csv", index=False)
    coverage = {
        "dataset": baseline["dataset"],
        "model_tags": model_tags,
        "fold_ids": sorted(fold_ids),
        "n_students": int(details[["fold_id", "student_id"]].drop_duplicates().shape[0]),
        "n_student_intervention_summaries": int(students.shape[0]),
        "sampling_mode": baseline["student_sampling"]["mode"],
        "eligible_students_per_fold": {
            str(payload["fold_id"]): payload["student_sampling"]["n_eligible_students"]
            for payload in payloads
        },
        "all_causal_order_checks_pass": all(
            value is True
            for payload in payloads
            for key, value in payload["checks"].items()
            if key.endswith("_causal_order_pass")
        ),
        "scope": (
            "A fixed length-stratified, matched observational replay sample. "
            "Student and fold summaries are descriptive; changing a binary response "
            "is a minimum valid edit, not an infinitesimal or causal intervention."
        ),
    }
    with (args.out / "coverage.json").open("w", encoding="utf-8") as handle:
        json.dump(coverage, handle, indent=2)
    print(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    main()
