from __future__ import annotations

import argparse
import importlib
import logging
import pathlib
import pickle
import sys
from pathlib import Path
from typing import Optional

from dataset_support import (
    DatasetPaths,
    dataset_from_metadata,
    normalise_dataset,
    resolve_artifact_dataset,
    resolve_dataset_paths,
)

ROOT = Path(__file__).parent
PROCESSED_DIR = ROOT / "processed"
PEBG_PATH = PROCESSED_DIR / "pebg_embeddings.pt"
OUTPUTS_ROOT = ROOT / "outputs"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Run-directory resolution
# ---------------------------------------------------------------------------

def _resolve_run_dir(
    model: str,
    tag: str | None,
    most_recent: bool,
    dataset: str | None = None,
) -> Path:
    """Return the outputs directory for a given model + tag combination."""
    model_key = "exkt" if model == "e-xkt" else "xkt"
    base = OUTPUTS_ROOT / model_key

    if most_recent:
        if not base.exists():
            raise FileNotFoundError(f"No outputs directory found at {base}")
        candidates = sorted(
            (p for p in base.iterdir() if p.is_dir() and (p / "checkpoint.pt").exists()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if dataset is not None:
            import torch

            requested = normalise_dataset(dataset)
            matching = []
            for candidate in candidates:
                checkpoint = torch.load(
                    candidate / "checkpoint.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                if dataset_from_metadata(checkpoint) == requested:
                    matching.append(candidate)
            candidates = matching
        if not candidates:
            suffix = f" for dataset {dataset}" if dataset is not None else ""
            raise FileNotFoundError(
                f"No run with a checkpoint.pt{suffix} found under {base}"
            )
        chosen = candidates[0]
        logger.info("--most-recent resolved to: %s", chosen)
        return chosen

    if tag is not None:
        run_dir = base / tag
        if not (run_dir / "checkpoint.pt").exists():
            raise FileNotFoundError(
                f"No checkpoint found at {run_dir / 'checkpoint.pt'}. "
                f"Available runs: {[p.name for p in base.iterdir() if p.is_dir()]}"
            )
        return run_dir

    raise ValueError("Specify --tag <name> or --most-recent to select a checkpoint.")


def resolve_checkpoint_dataset_paths(
    run_dir: Path,
    dataset: str | None = None,
    processed_dir: Path | None = None,
    pebg_path: Path | None = None,
) -> tuple[DatasetPaths, dict]:
    """Load a run checkpoint and resolve its dataset-local input paths.

    Checkpoints without dataset metadata are historical ASSISTments 2009
    models.  An explicit conflicting ``dataset`` is rejected.
    """
    import torch

    checkpoint_path = run_dir / "checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    resolved_dataset = resolve_artifact_dataset(
        checkpoint, dataset, artifact_name=str(checkpoint_path)
    )
    paths = resolve_dataset_paths(
        resolved_dataset, ROOT, processed_dir=processed_dir, pebg_path=pebg_path
    )
    return paths, checkpoint
