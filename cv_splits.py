"""
Create stratified student-level CV split manifests for XKT/e-XKT.

The manifest separates students into a tuning pool and a final evaluation
pool, then assigns stratified folds inside each pool. Stratification crosses
sequence-length quantiles with student-accuracy quantiles.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_support import (
    DATASET_CHOICES,
    normalise_dataset,
    resolve_dataset_paths,
)

ROOT = Path(__file__).resolve().parent


def derive_component_seed(
    repetition_seed: int,
    component: str,
    unit: int = 0,
) -> int:
    """Derive a stable uint32 seed for one stage of a repetition.

    The declared repetition roots (42, 43, 44 in the planned analysis) remain
    easy to audit, while partitioning, inner splitting, PEBG, and model fitting
    receive independent deterministic random streams.
    """
    if int(repetition_seed) < 0:
        raise ValueError("repetition_seed must be non-negative.")
    if not component:
        raise ValueError("component must be non-empty.")
    if int(unit) < 0:
        raise ValueError("unit must be non-negative.")
    payload = f"pxkt-repetition-seed-v1|{int(repetition_seed)}|{component}|{int(unit)}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)

def _quantile_codes(values: pd.Series, n_bins: int) -> pd.Series:
    """Return robust qcut bin codes, falling back to one bin when needed."""
    if values.nunique(dropna=True) <= 1:
        return pd.Series(np.zeros(len(values), dtype=int), index=values.index)

    codes = pd.qcut(values, q=n_bins, labels=False, duplicates="drop")
    return codes.fillna(0).astype(int)


def _assign_pool(
    df: pd.DataFrame,
    tune_ratio: float,
    seed: int,
) -> pd.Series:
    rng = np.random.default_rng(seed)
    pool = pd.Series("eval", index=df.index, dtype=object)

    for _, idx in df.groupby("stratum").groups.items():
        idx = np.array(list(idx))
        rng.shuffle(idx)
        n_tune = int(round(len(idx) * tune_ratio))
        if len(idx) > 1:
            n_tune = min(max(n_tune, 1), len(idx) - 1)
        pool.iloc[idx[:n_tune]] = "tune"

    return pool


def _assign_folds(
    df: pd.DataFrame,
    n_folds: int,
    seed: int,
) -> pd.Series:
    rng = np.random.default_rng(seed)
    fold_id = pd.Series(-1, index=df.index, dtype=int)

    for (_, _), group in df.groupby(["pool", "stratum"]):
        idx = np.array(group.index.tolist())
        rng.shuffle(idx)
        for pos, row_idx in enumerate(idx):
            fold_id.loc[row_idx] = pos % n_folds

    return fold_id


def build_manifest(
    processed_dir: Path,
    seed: int,
    tune_ratio: float,
    n_folds: int,
    min_seq_len: int,
    max_seq_len: int,
    n_bins: int,
    dataset: str = "assist2009",
) -> dict:
    dataset = normalise_dataset(dataset)
    logs = pd.read_csv(processed_dir / "student_logs.csv")

    per_student = (
        logs.groupby("student_id")
        .agg(seq_len_raw=("correct", "size"), accuracy=("correct", "mean"))
        .reset_index()
    )
    per_student = per_student[per_student["seq_len_raw"] >= min_seq_len].copy()
    if per_student.empty:
        raise ValueError("No eligible students found for the requested min_seq_len.")

    per_student["seq_len"] = per_student["seq_len_raw"].clip(upper=max_seq_len)
    per_student["len_bin"] = _quantile_codes(per_student["seq_len"], n_bins)
    per_student["acc_bin"] = _quantile_codes(per_student["accuracy"], n_bins)
    per_student["stratum"] = (
        "L" + per_student["len_bin"].astype(str)
        + "_A" + per_student["acc_bin"].astype(str)
    )

    per_student = per_student.sort_values("student_id").reset_index(drop=True)
    per_student["pool"] = _assign_pool(per_student, tune_ratio, seed)
    per_student["fold_id"] = _assign_folds(per_student, n_folds, seed + 10_000)

    students = [
        {
            "student_id": int(row.student_id),
            "seq_len": int(row.seq_len),
            "accuracy": float(row.accuracy),
            "pool": str(row.pool),
            "fold_id": int(row.fold_id),
            "stratum": str(row.stratum),
        }
        for row in per_student.itertuples(index=False)
    ]

    summary = {
        "eligible_students": int(len(per_student)),
        "pool_counts": {
            str(k): int(v) for k, v in per_student["pool"].value_counts().sort_index().items()
        },
        "fold_counts": {
            pool: {
                str(k): int(v)
                for k, v in subset["fold_id"].value_counts().sort_index().items()
            }
            for pool, subset in per_student.groupby("pool")
        },
        "stratum_counts": {
            str(k): int(v)
            for k, v in per_student["stratum"].value_counts().sort_index().items()
        },
    }

    return {
        "version": 2,
        "dataset": dataset,
        "processed_dir": str(processed_dir),
        "seed": seed,
        "tune_ratio": tune_ratio,
        "n_folds": n_folds,
        "min_seq_len": min_seq_len,
        "max_seq_len": max_seq_len,
        "n_bins": n_bins,
        "stratify": ["seq_len", "accuracy"],
        "students": students,
        "summary": summary,
    }


def build_repeated_eval_manifest(
    base_manifest: dict,
    repetition_seed: int,
    base_manifest_path: Path | None = None,
    dataset: str | None = None,
) -> dict:
    """Reassign evaluation-pool folds while preserving original pool membership.

    Tuning students and their fold labels are copied unchanged. Only students
    already assigned to the evaluation pool receive new stratified outer-fold
    labels. This is the repeated-evaluation protocol used for XKT/P-XKT.
    """
    required = {"students", "n_folds", "min_seq_len", "max_seq_len"}
    missing = sorted(required - set(base_manifest))
    if missing:
        raise ValueError(f"Base manifest is missing required keys: {missing}")

    declared_dataset = base_manifest.get("dataset")
    if declared_dataset is None:
        if dataset is None:
            raise ValueError(
                "Legacy base manifest has no dataset field; supply the dataset "
                "explicitly."
            )
        effective_dataset = normalise_dataset(dataset)
    else:
        effective_dataset = normalise_dataset(declared_dataset)
        if dataset is not None and normalise_dataset(dataset) != effective_dataset:
            raise ValueError(
                f"Requested dataset {dataset!r} does not match base manifest "
                f"dataset {effective_dataset!r}."
            )

    students = copy.deepcopy(base_manifest["students"])
    frame = pd.DataFrame(students)
    required_columns = {"student_id", "pool", "fold_id", "stratum"}
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(
            f"Base manifest students are missing fields: {missing_columns}"
        )
    if frame["student_id"].duplicated().any():
        raise ValueError("Base manifest contains duplicate student_id values.")
    pools = set(frame["pool"].astype(str))
    if not {"tune", "eval"}.issubset(pools):
        raise ValueError("Base manifest must contain both tune and eval pools.")

    n_folds = int(base_manifest["n_folds"])
    outer_fold_seed = derive_component_seed(
        repetition_seed, "outer_eval_folds"
    )
    eval_mask = frame["pool"].astype(str) == "eval"
    reassigned = _assign_folds(frame.loc[eval_mask].copy(), n_folds, outer_fold_seed)
    frame.loc[eval_mask, "fold_id"] = reassigned.astype(int)

    for index, row in frame.iterrows():
        students[index]["fold_id"] = int(row["fold_id"])

    pool_counts = {
        str(key): int(value)
        for key, value in frame["pool"].value_counts().sort_index().items()
    }
    fold_counts = {
        str(pool): {
            str(key): int(value)
            for key, value in subset["fold_id"].value_counts().sort_index().items()
        }
        for pool, subset in frame.groupby("pool")
    }
    summary = copy.deepcopy(base_manifest.get("summary", {}))
    summary.update(
        {
            "eligible_students": int(len(frame)),
            "pool_counts": pool_counts,
            "fold_counts": fold_counts,
        }
    )

    derived = copy.deepcopy(base_manifest)
    derived.update(
        {
            "version": max(int(base_manifest.get("version", 1)), 3),
            "dataset": effective_dataset,
            "seed": int(repetition_seed),
            "repetition_seed": int(repetition_seed),
            "seed_policy": "independent_components_v1",
            "outer_fold_seed": outer_fold_seed,
            "base_manifest": (
                str(base_manifest_path) if base_manifest_path is not None else None
            ),
            "base_manifest_seed": base_manifest.get("seed"),
            "pool_membership_preserved": True,
            "folds_reassigned_pool": "eval",
            "students": students,
            "summary": summary,
        }
    )
    return derived


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create stratified XKT CV split manifest.")
    parser.add_argument("--dataset", choices=DATASET_CHOICES, default="assist2009")
    parser.add_argument(
        "--base-manifest",
        type=Path,
        default=None,
        help=(
            "Preserve this manifest's pool membership and reassign only eval "
            "folds using --seed (repeated-evaluation protocol)."
        ),
    )
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tune-ratio", type=float, default=0.30)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--min-seq-len", type=int, default=10)
    parser.add_argument("--max-seq-len", type=int, default=200)
    parser.add_argument("--n-bins", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.base_manifest is not None:
        with args.base_manifest.open("r", encoding="utf-8") as fh:
            base_manifest = json.load(fh)
        manifest = build_repeated_eval_manifest(
            base_manifest,
            repetition_seed=args.seed,
            base_manifest_path=args.base_manifest,
            dataset=args.dataset,
        )
    else:
        paths = resolve_dataset_paths(args.dataset, ROOT, args.processed_dir)
        args.dataset = paths.dataset
        args.processed_dir = paths.processed_dir
        manifest = build_manifest(
            processed_dir=args.processed_dir,
            seed=args.seed,
            tune_ratio=args.tune_ratio,
            n_folds=args.n_folds,
            min_seq_len=args.min_seq_len,
            max_seq_len=args.max_seq_len,
            n_bins=args.n_bins,
            dataset=args.dataset,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"Wrote split manifest to {args.out}")
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
