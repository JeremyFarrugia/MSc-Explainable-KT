"""Prepare the official DKT Synthetic-5 release for XKT/P-XKT.

The upstream release stores one response matrix and one item-information file
per generated variant. Rows are students, columns are the common 50-item
sequence, and the information file stores released item statistics, the
generating concept ID, and the generating IRT difficulty.

This command deliberately writes one processed directory per variant. It also
preserves the paper's fixed split: students 0--1999 are the official training
set and students 2000--3999 are the official test set.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile
import urllib.request
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


RAW_ROOT = (
    "https://raw.githubusercontent.com/chrispiech/"
    "DeepKnowledgeTracing/master/data/synthetic"
)
RESPONSE_TEMPLATE = "naive_c5_q50_s4000_v{variant}.csv"
INFO_TEMPLATE = "naive_c5_q50_s4000_v{variant}_info.txt"
EXPECTED_STUDENTS = 4000
EXPECTED_ITEMS = 50
EXPECTED_CONCEPTS = 5
OFFICIAL_TRAIN_STUDENTS = 2000


def parse_variants(raw: str) -> list[int]:
    """Parse comma-separated integers and inclusive ranges."""
    variants: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_raw, end_raw = part.split("-", 1)
            start, end = int(start_raw), int(end_raw)
            if end < start:
                raise ValueError(f"Descending variant range is invalid: {part}")
            variants.extend(range(start, end + 1))
        else:
            variants.append(int(part))
    result = sorted(set(variants))
    if not result or result[0] < 0 or result[-1] > 19:
        raise ValueError("Synthetic-5 variants must be in the inclusive range 0--19.")
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _find_source_file(source_dir: Path, variant: int, info: bool) -> Path:
    name = (
        INFO_TEMPLATE.format(variant=variant)
        if info
        else RESPONSE_TEMPLATE.format(variant=variant)
    )
    candidates = [
        source_dir / ("info" if info else "") / name,
        source_dir / name,
        source_dir / "data" / "synthetic" / ("info" if info else "") / name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find {name} under {source_dir}. Expected an official "
        "DeepKnowledgeTracing repository/data/synthetic layout or a flat folder."
    )


def _download_variant(download_dir: Path, variant: int) -> tuple[Path, Path]:
    response_name = RESPONSE_TEMPLATE.format(variant=variant)
    info_name = INFO_TEMPLATE.format(variant=variant)
    response_path = download_dir / response_name
    info_path = download_dir / "info" / info_name
    info_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f"{RAW_ROOT}/{response_name}", response_path)
    urllib.request.urlretrieve(f"{RAW_ROOT}/info/{info_name}", info_path)
    return response_path, info_path


def _read_responses(path: Path) -> np.ndarray:
    rows: list[list[int]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if row:
                rows.append([int(value) for value in row])
    responses = np.asarray(rows, dtype=np.int8)
    if responses.shape != (EXPECTED_STUDENTS, EXPECTED_ITEMS):
        raise ValueError(
            f"{path} has shape {responses.shape}; expected "
            f"({EXPECTED_STUDENTS}, {EXPECTED_ITEMS})."
        )
    if not np.isin(responses, [0, 1]).all():
        raise ValueError(f"{path} contains responses outside {{0, 1}}.")
    return responses


def _read_item_truth(path: Path) -> pd.DataFrame:
    rows: list[list[float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(
                [float(value) for value in re.split(r"[\t, ]+", stripped)]
            )
    if len(rows) != EXPECTED_ITEMS or any(len(row) != 4 for row in rows):
        raise ValueError(
            f"{path} must contain {EXPECTED_ITEMS} rows and four columns."
        )
    frame = pd.DataFrame(
        rows,
        columns=[
            "released_mean_probability",
            "released_probability_sd",
            "true_kc_id",
            "true_item_difficulty",
        ],
    )
    frame.insert(0, "question_id", np.arange(EXPECTED_ITEMS, dtype=int))
    frame["true_kc_id"] = frame["true_kc_id"].astype(int)
    if not frame["true_kc_id"].between(0, EXPECTED_CONCEPTS - 1).all():
        raise ValueError(f"{path} contains a concept ID outside 0--4.")
    return frame


def prepare_variant(
    response_path: Path,
    info_path: Path,
    output_root: Path,
    variant: int,
) -> Path:
    """Convert one official variant to the project's processed-table format."""
    responses = _read_responses(response_path)
    truth = _read_item_truth(info_path)
    variant_dir = output_root / f"v{variant}"
    variant_dir.mkdir(parents=True, exist_ok=True)

    student_ids = np.repeat(np.arange(EXPECTED_STUDENTS), EXPECTED_ITEMS)
    question_ids = np.tile(np.arange(EXPECTED_ITEMS), EXPECTED_STUDENTS)
    logs = pd.DataFrame(
        {
            "student_id": student_ids,
            "question_id": question_ids,
            "order_id": question_ids,
            "correct": responses.reshape(-1),
            "hint_count": 0,
            "bottom_hint": 0,
            "is_scaffold": 0,
            "response_time_ms": 0,
        }
    )
    logs.to_csv(variant_dir / "student_logs.csv", index=False)

    item_accuracy = responses.mean(axis=0)
    questions = pd.DataFrame(
        {
            "question_id": np.arange(EXPECTED_ITEMS),
            "kc_ids": truth["true_kc_id"].astype(str),
            "co_idx": truth["true_kc_id"],
            "question_type": "synthetic",
            "avg_correct": item_accuracy,
            "avg_response_time_ms": 0.0,
            "hint_total": 0,
            "text_content": "",
        }
    )
    questions.to_csv(variant_dir / "questions.csv", index=False)
    pd.DataFrame(
        {
            "kc_id": np.arange(EXPECTED_CONCEPTS),
            "kc_name": [
                f"Synthetic concept {index + 1}"
                for index in range(EXPECTED_CONCEPTS)
            ],
        }
    ).to_csv(variant_dir / "kcs.csv", index=False)
    pd.DataFrame(
        {
            "co_idx": np.arange(EXPECTED_CONCEPTS),
            "kc_ids": np.arange(EXPECTED_CONCEPTS).astype(str),
        }
    ).to_csv(variant_dir / "kc_combos.csv", index=False)
    truth.to_csv(variant_dir / "synthetic_truth.csv", index=False)

    split = {
        "version": 1,
        "dataset": "synthetic5",
        "variant": variant,
        "protocol": "official_fixed_train_test",
        "train_student_ids": list(range(OFFICIAL_TRAIN_STUDENTS)),
        "test_student_ids": list(
            range(OFFICIAL_TRAIN_STUDENTS, EXPECTED_STUDENTS)
        ),
        "note": (
            "Uses the paper-stated non-overlapping 2,000/2,000 split. "
            "It intentionally does not reproduce the upstream Lua loader's "
            "one-row boundary overlap."
        ),
    }
    (variant_dir / "official_split.json").write_text(
        json.dumps(split, indent=2), encoding="utf-8"
    )
    metadata = {
        "version": 1,
        "dataset": "synthetic5",
        "variant": variant,
        "adapter": "official_dkt_synthetic5",
        "source_repository": (
            "https://github.com/chrispiech/DeepKnowledgeTracing/"
            "tree/master/data/synthetic"
        ),
        "source_response_file": response_path.name,
        "source_info_file": info_path.name,
        "source_response_sha256": _sha256(response_path),
        "source_info_sha256": _sha256(info_path),
        "n_students": EXPECTED_STUDENTS,
        "n_questions": EXPECTED_ITEMS,
        "n_kcs": EXPECTED_CONCEPTS,
        "sequence_length": EXPECTED_ITEMS,
        "official_train_students": OFFICIAL_TRAIN_STUDENTS,
        "official_test_students": EXPECTED_STUDENTS - OFFICIAL_TRAIN_STUDENTS,
        "has_response_time": False,
        "generating_guess_probability": 0.25,
        "generating_item_discrimination": 1.0,
        "truth_usage": (
            "synthetic_truth.csv is evaluation-only and must not be used "
            "for tuning or model inputs except true_kc_id when running the "
            "explicitly labelled tagged-recovery protocol."
        ),
    }
    (variant_dir / "dataset_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return variant_dir


def prepare_all(
    output_root: Path,
    variants: Iterable[int],
    source_dir: Path | None = None,
) -> list[Path]:
    prepared: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="synthetic5_") as temp:
        temp_dir = Path(temp)
        for variant in variants:
            if source_dir is None:
                response_path, info_path = _download_variant(temp_dir, variant)
            else:
                response_path = _find_source_file(source_dir, variant, info=False)
                info_path = _find_source_file(source_dir, variant, info=True)
            prepared.append(
                prepare_variant(
                    response_path=response_path,
                    info_path=info_path,
                    output_root=output_root,
                    variant=variant,
                )
            )
    manifest = {
        "version": 1,
        "dataset": "synthetic5",
        "prepared_variants": sorted(
            int(path.name.removeprefix("v"))
            for path in output_root.glob("v*")
            if path.is_dir()
            and path.name.removeprefix("v").isdigit()
            and (path / "dataset_metadata.json").exists()
        ),
        "development_variants": [0, 1, 2, 3, 4],
        "evaluation_variants": list(range(5, 20)),
        "selection_rule": (
            "Tune on validation AUC aggregated across variants 0--4; freeze "
            "the selected configuration before evaluating variants 5--19."
        ),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "benchmark_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return prepared


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the official DKT Synthetic-5 benchmark."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help=(
            "Optional local DeepKnowledgeTracing/data/synthetic folder or "
            "repository root. If omitted, official raw GitHub files are downloaded."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("processed") / "synthetic5",
    )
    parser.add_argument(
        "--variants",
        default="0-19",
        help="Comma-separated variants/ranges, e.g. 0-4,7 (default: 0-19).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        variants = parse_variants(args.variants)
        prepared = prepare_all(args.output, variants, args.source_dir)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    for path in prepared:
        print(f"Prepared {path}")
    print(f"Wrote {args.output / 'benchmark_manifest.json'}")


if __name__ == "__main__":
    main()
