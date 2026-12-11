"""
CLI entry point for PEBG question embedding pre-training.

Runs the second stage of the XKT preprocessing pipeline.
Requires the four CSVs produced by ``preprocessing.run`` (stage 1).

Reference
---------
Liu, Y. et al. (2020). "Improving Knowledge Tracing via Pre-training
Question Embeddings." IJCAI-20, pp. 1556-1562.

Example — leak-free (recommended)
-----------------------------------
Pass ``--student-logs`` so that per-question statistics (avg_correct,
avg_response_time_ms) are computed from train students only.  The seed and
ratios must match those used in ``xkt/train.py`` so the splits align.

    python -m preprocessing.run_pebg \\
        --processed     processed/ \\
        --student-logs  processed/student_logs.csv \\
        --output        processed/pebg_embeddings.pt \\
        --seed          42 \\
        --train-ratio   0.8 \\
        --val-ratio     0.1 \\
        --min-seq-len   10

Example — original (uses all-student stats)
--------------------------------------------
    python -m preprocessing.run_pebg \\
        --processed  processed/ \\
        --output     processed/pebg_embeddings.pt
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing.pebg import run_pebg
from dataset_support import DATASET_CHOICES, resolve_dataset_paths
from config_loader import load_config

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Pre-train PEBG question embeddings (Liu et al., IJCAI-20) "
            "from the CSV tables produced by the DatasetProcessor."
        )
    )
    parser.add_argument(
        "--dataset", choices=DATASET_CHOICES, default="assist2009",
        help="Dataset vocabulary to pre-train for (default: assist2009).",
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--processed", default=None,
        help="Directory containing questions.csv, kcs.csv, kc_combos.csv "
             "(defaults to the selected dataset's processed directory).",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output path (defaults to <processed>/pebg_embeddings.pt).",
    )
    parser.add_argument(
        "--epochs", type=int, default=30,
        help="Number of training epochs (default: 30).",
    )
    parser.add_argument(
        "--dim-v", type=int, default=64,
        help="Vertex feature embedding dimension d_v (default: 64, paper default).",
    )
    parser.add_argument(
        "--dim-e", type=int, default=128,
        help="Output question embedding dimension d (default: 128, paper default, note that XKT uses 64 in their paper).",
    )
    parser.add_argument(
        "--lam", type=float, default=0.5, dest="lam",
        help="Graph vs. difficulty loss weight λ (default: 0.5, paper default).",
    )
    parser.add_argument(
        "--lr", type=float, default=0.001,
        help="Adam learning rate (default: 0.001, paper default).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=256,
        help="Mini-batch size for the difficulty regression loss L4 (default: 256).",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.5,
        help="Product-layer dropout probability (default: 0.5, paper default).",
    )
    # ── Split-aware options (eliminate leakage from val/test students) ───────
    parser.add_argument(
        "--student-logs", default=None, metavar="PATH",
        help="Path to student_logs.csv produced by preprocessing step 1. "
             "When provided, avg_correct and avg_response_time_ms are computed "
             "from train-split students only, preventing val/test data from "
             "leaking into the PEBG difficulty regression target (L4) and "
             "attribute features.  Use --seed, --train-ratio, --val-ratio, and "
             "--min-seq-len to control the split — these must match the values "
             "used in xkt/train.py.",
    )
    parser.add_argument(
        "--train-ratio", type=float, default=0.8,
        help="Fraction of students for the train split (default: 0.8). "
             "Must match xkt/train.py.",
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.1,
        help="Fraction of students for the validation split (default: 0.1). "
             "Must match xkt/train.py.",
    )
    parser.add_argument(
        "--min-seq-len", type=int, default=10,
        help="Minimum interactions to include a student in the split (default: 10). "
             "Must match xkt/train.py.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed for the student split (default: 42). Must match xkt/train.py.",
    )
    args = load_config(parser)
    paths = resolve_dataset_paths(
        args.dataset, ROOT, processed_dir=args.processed, pebg_path=args.output
    )
    args.dataset = paths.dataset
    args.processed = paths.processed_dir
    args.output = paths.pebg_path
    if args.student_logs is None:
        candidate_logs = args.processed / "student_logs.csv"
    else:
        candidate_logs = Path(args.student_logs)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    # ── Optionally restrict question stats to train students only ────────────
    # Mirrors the split logic in xkt/data.py get_dataloaders() so the same
    # students end up in the train set regardless of which script runs first.
    train_logs = None
    if args.student_logs is not None:
        logs_df = pd.read_csv(candidate_logs)
        # Filter by min_seq_len to match xkt/data.py behaviour.
        counts    = logs_df.groupby("student_id").size()
        valid     = sorted(counts[counts >= args.min_seq_len].index.tolist())
        rng       = np.random.default_rng(args.seed)
        perm      = rng.permutation(len(valid))
        n_train   = int(len(perm) * args.train_ratio)
        train_sids = {valid[i] for i in perm[:n_train]}
        train_logs = logs_df[logs_df["student_id"].isin(train_sids)].copy()
        logging.info(
            "Student split: %d train / %d val+test (seed=%d, min_seq_len=%d)",
            len(train_sids), len(valid) - len(train_sids),
            args.seed, args.min_seq_len,
        )

    run_pebg(
        processed_dir=args.processed,
        output_path=args.output,
        epochs=args.epochs,
        d_v=args.dim_v,
        d=args.dim_e,
        lam=args.lam,
        lr=args.lr,
        batch_size=args.batch_size,
        dropout_p=args.dropout,
        train_logs=train_logs,
        dataset=args.dataset,
    )


if __name__ == "__main__":
    main()
