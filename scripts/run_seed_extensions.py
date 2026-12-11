#!/usr/bin/env python
"""Run the declared 45/46 A1--M1 repeated-evaluation extension."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def commands(dataset: str, seed: int, args: argparse.Namespace) -> list[list[str]]:
    base = Path("outputs/cv/splits") / f"{dataset}_seed42.json"
    repeated = Path("outputs/cv/splits") / f"{dataset}_repetition_seed{seed}.json"
    batch_tag = f"{dataset}-repetition-seed{seed}"
    split = [
        sys.executable, "cv_splits.py", "--dataset", dataset,
        "--base-manifest", str(base), "--seed", str(seed), "--out", str(repeated),
    ]
    train = [
        sys.executable, "cv_ablate.py", "--config-dir", "configs/ablations",
        "--include", "A1_exkt_full.json", "--include", "M1_xkt_baseline.json",
        "--dataset", dataset, "--split-manifest", str(repeated),
        "--repetition-seed", str(seed), "--tag", batch_tag,
        "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
        "--diagnostics", "full", "--device", args.device,
        "--fold-workers", str(args.fold_workers),
    ]
    if dataset == "assist2017":
        train.extend([
            "--exkt-best-config",
            "configs/selected/assist2017_exkt.json",
            "--xkt-best-config",
            "configs/selected/assist2017_xkt.json",
        ])
    return [split, train]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=["assist2009", "assist2017"],
                        default=["assist2009", "assist2017"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--fold-workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if any(seed < 0 for seed in args.seeds):
        parser.error("Seeds must be non-negative")
    if args.epochs < 1 or args.batch_size < 1 or args.fold_workers < 1:
        parser.error("Epochs, batch size, and fold workers must be positive")

    for dataset in args.datasets:
        for seed in args.seeds:
            for command in commands(dataset, seed, args):
                print(" ".join(command), flush=True)
                if not args.dry_run:
                    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
