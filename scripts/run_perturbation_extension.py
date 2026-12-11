#!/usr/bin/env python
"""Run and combine the declared five-fold, length-balanced A1--M1 audit."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=["assist2009", "assist2017"],
                        default=["assist2009", "assist2017"])
    parser.add_argument("--fold-ids", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--max-students", type=int, default=12)
    parser.add_argument("--max-timesteps", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if any(fold < 0 for fold in args.fold_ids):
        parser.error("Fold IDs must be non-negative")
    if args.max_students < 1 or args.max_timesteps < 1:
        parser.error("Student and timestep limits must be positive")

    for dataset in args.datasets:
        batch = (
            "outputs/cv/ablations/initial-ablations"
            if dataset == "assist2009" else "outputs/cv/ablations/assist2017-ablations"
        )
        audit_dirs = []
        for fold in args.fold_ids:
            tag = f"{dataset}-expanded-stability-fold{fold}"
            audit_dirs.append(Path("outputs/cv/sequence_perturbations") / tag)
            command = [
                sys.executable, "scripts/audit_sequence_perturbations.py",
                "--ablation-batch", batch, "--dataset", dataset,
                "--fold-id", str(fold), "--student-sampling", "length-stratified",
                "--max-students", str(args.max_students),
                "--max-timesteps", str(args.max_timesteps),
                "--budget-timesteps", "4", "--budget-repetitions", "3",
                "--device", args.device, "--tag", tag,
            ]
            print(" ".join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=ROOT, check=True)
        combined = [
            sys.executable, "scripts/summarise_sequence_perturbations.py",
            *[part for directory in audit_dirs for part in ("--audit-dir", str(directory))],
            "--out", f"outputs/cv/sequence_perturbations/{dataset}-expanded-stability-combined",
        ]
        print(" ".join(combined), flush=True)
        if not args.dry_run:
            subprocess.run(combined, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
