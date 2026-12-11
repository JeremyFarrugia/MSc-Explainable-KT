"""Audit gaps introduced by the observational preprocessing filters.

The audit follows the interaction-level representation used by the processor:
duplicate rows describing the same student action are collapsed, learners are
retained only when at least ten filtered interactions remain, and removed
prefixes and suffixes are distinguished from blocks inside the retained
history.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterator


ROOT = Path(__file__).resolve().parents[1]
MISSING = {"", "na", "null", "nan", "none", "noskill"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit action blocks removed by the ASSISTments filters."
    )
    parser.add_argument(
        "--dataset",
        choices=("assist2009", "assist2017", "both"),
        default="both",
    )
    parser.add_argument(
        "--assist2009",
        type=Path,
        default=ROOT / "assist2009-skill-builder.csv",
    )
    parser.add_argument(
        "--assist2017", type=Path, default=ROOT / "assist2017.csv"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "dataset_filter_gap_audit.json",
    )
    return parser.parse_args()


def as_int(value: str, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def as_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def iter_actions(
    path: Path, dataset: str
) -> Iterator[tuple[str, tuple[str, ...], tuple[float, int], bool]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for sequence, row in enumerate(reader):
            if dataset == "assist2009":
                student = row["user_id"].strip()
                order = as_int(row["order_id"])
                question = row["problem_id"].strip()
                action_key = (student, question, str(order))
                sort_key = (float(order), sequence)
                skill = row["skill_id"].strip().lower()
                retained = (
                    as_int(row["original"]) == 1
                    and as_int(row["attempt_count"]) == 1
                    and skill not in MISSING
                )
            else:
                student = row["studentId"].strip()
                year = row["SY ASSISTments Usage"].strip()
                order = as_int(row["action_num"])
                question = row["problemId"].strip()
                action_key = (student, year, question, str(order))
                start = as_float(row["startTime"], default=float(order))
                sort_key = (start, order)
                skill = row["skill"].strip().lower()
                correct = as_int(row["correct"], default=-1)
                retained = (
                    as_int(row["original"]) == 1
                    and as_int(row["attemptCount"]) == 1
                    and skill not in MISSING
                    and correct in (0, 1)
                    and as_int(row["hint"]) == 0
                )
            yield student, action_key, sort_key, retained


def summarise(path: Path, dataset: str) -> dict[str, int | float | str]:
    retained_actions: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for student, action_key, _, retained in iter_actions(path, dataset):
        if retained:
            retained_actions[student].add(action_key)

    retained_students = {
        student
        for student, actions in retained_actions.items()
        if len(actions) >= 10
    }

    actions_by_student: dict[
        str, dict[tuple[str, ...], tuple[tuple[float, int], bool]]
    ] = defaultdict(dict)
    for student, action_key, sort_key, retained in iter_actions(path, dataset):
        if student not in retained_students:
            continue
        existing = actions_by_student[student].get(action_key)
        if existing is None:
            actions_by_student[student][action_key] = (sort_key, retained)
        else:
            actions_by_student[student][action_key] = (
                min(existing[0], sort_key), existing[1] or retained
            )

    raw_actions = retained_count = internal_removed = 0
    prefix_removed = suffix_removed = learners_with_gap = 0
    block_lengths: list[int] = []
    blocks_per_learner: list[int] = []

    for actions in actions_by_student.values():
        ordered = sorted(actions.values(), key=lambda action: action[0])
        flags = [retained for _, retained in ordered]
        raw_actions += len(flags)
        retained_count += sum(flags)
        first = flags.index(True)
        last = len(flags) - 1 - flags[::-1].index(True)
        prefix_removed += first
        suffix_removed += len(flags) - last - 1

        learner_blocks: list[int] = []
        current = 0
        for retained in flags[first : last + 1]:
            if retained:
                if current:
                    learner_blocks.append(current)
                    current = 0
            else:
                current += 1
                internal_removed += 1
        if current:
            learner_blocks.append(current)
        if learner_blocks:
            learners_with_gap += 1
        block_lengths.extend(learner_blocks)
        blocks_per_learner.append(len(learner_blocks))

    modes = statistics.multimode(block_lengths)
    learner_modes = statistics.multimode(blocks_per_learner)
    return {
        "dataset": dataset,
        "retained_learners": len(retained_students),
        "raw_actions_for_retained_learners": raw_actions,
        "retained_actions": retained_count,
        "internal_removed_actions": internal_removed,
        "learners_with_internal_gap": learners_with_gap,
        "internal_removed_action_blocks": len(block_lengths),
        "block_length_mean": round(statistics.mean(block_lengths), 2),
        "block_length_median": statistics.median(block_lengths),
        "block_length_mode": min(modes),
        "block_length_maximum": max(block_lengths),
        "blocks_per_learner_mean": round(statistics.mean(blocks_per_learner), 2),
        "blocks_per_learner_median": statistics.median(blocks_per_learner),
        "blocks_per_learner_mode": min(learner_modes),
        "blocks_per_learner_maximum": max(blocks_per_learner),
        "removed_prefix_actions": prefix_removed,
        "removed_suffix_actions": suffix_removed,
    }


def main() -> None:
    args = parse_args()
    selected = (
        ("assist2009", args.assist2009),
        ("assist2017", args.assist2017),
    )
    if args.dataset != "both":
        selected = tuple(pair for pair in selected if pair[0] == args.dataset)
    results = [summarise(path.resolve(), dataset) for dataset, path in selected]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
