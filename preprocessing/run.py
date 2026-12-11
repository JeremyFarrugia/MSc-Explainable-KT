"""
CLI entry point for the preprocessing pipeline.

Example:
    python -m preprocessing.run \
        --input assist2009-skill-builder.csv \
        --output processed/ \
        --adapter assistments2009 \
        --min-seq-len 10 \
        --no-merge-kcs   # keep every raw skill_id as a distinct KC

    python -m preprocessing.run \
        --input assist2017.csv \
        --output processed/assist2017/ \
        --adapter assistments2017 \
        --min-seq-len 10
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from preprocessing.processor import DatasetProcessor


def _get_adapter(name: str, input_path: str):
    """Return an iterator of RawInteractions for the requested adapter."""
    if name == "assistments2009":
        from preprocessing.adapters.assistments2009 import iter_interactions
        return iter_interactions(input_path)
    elif name == "assistments2017":
        from preprocessing.adapters.assistments2017 import iter_interactions
        return iter_interactions(input_path)
    else:
        raise ValueError(
            f"Unknown adapter '{name}'. "
            "Supported: assistments2009, assistments2017"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess a raw knowledge-tracing dataset into XKT-ready CSV tables."
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to the raw dataset CSV file."
    )
    parser.add_argument(
        "--output", required=True,
        help="Directory to write output CSV tables (created if it does not exist)."
    )
    parser.add_argument(
        "--adapter", default="assistments2009",
        choices=("assistments2009", "assistments2017"),
        help="Dataset adapter to use (default: assistments2009)."
    )
    parser.add_argument(
        "--min-seq-len", type=int, default=10,
        help="Minimum number of interactions required to keep a student (default: 10)."
    )
    parser.add_argument(
        "--merge-kcs", default=True, action=argparse.BooleanOptionalAction,
        help=(
            "Merge skill_ids that share the same skill_name into one KC. "
            "Recommended (default: enabled).  Pass --no-merge-kcs to disable."
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger(__name__)

    log.info("Adapter     : %s", args.adapter)
    log.info("Input       : %s", args.input)
    log.info("Output      : %s", args.output)
    log.info("Min seq len : %d", args.min_seq_len)
    log.info("Merge KCs   : %s", args.merge_kcs)

    interactions = _get_adapter(args.adapter, args.input)
    processor = DatasetProcessor(
        output_dir=args.output,
        min_seq_len=args.min_seq_len,
        merge_duplicate_kcs=args.merge_kcs,
    )
    processor.run(interactions)
    dataset = "assist2009" if args.adapter == "assistments2009" else "assist2017"
    metadata = {
        "version": 1,
        "dataset": dataset,
        "adapter": args.adapter,
        "min_seq_len": args.min_seq_len,
        "merge_duplicate_kcs": args.merge_kcs,
        "source_file": Path(args.input).name,
    }
    metadata_path = Path(args.output) / "dataset_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    log.info("Dataset metadata: %s", metadata_path)

    log.info("Done.")


if __name__ == "__main__":
    main()
