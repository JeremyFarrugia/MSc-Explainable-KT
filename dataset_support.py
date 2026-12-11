"""Shared dataset selection and artifact metadata helpers.

The project supports independently preprocessed real and synthetic datasets. A
dataset identifier is part of model compatibility: question IDs, KC IDs,
question-type vocabularies, and consequently tensor shapes are dataset-local.

New artifacts store the canonical identifier explicitly.  Historical model
checkpoints and manifests predate that field and are treated as ASSISTments
2009, which preserves their original behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping


DEFAULT_DATASET = "assist2009"
DATASET_CHOICES = ("assist2009", "assist2017", "synthetic5")

_ALIASES = {
    "2009": "assist2009",
    "assist09": "assist2009",
    "assist2009": "assist2009",
    "assistments2009": "assist2009",
    "2017": "assist2017",
    "assist17": "assist2017",
    "assist2017": "assist2017",
    "assistments2017": "assist2017",
    "synthetic": "synthetic5",
    "synthetic5": "synthetic5",
    "simulated5": "synthetic5",
    "dkt5": "synthetic5",
}


@dataclass(frozen=True)
class DatasetPaths:
    dataset: str
    processed_dir: Path
    pebg_path: Path


def normalise_dataset(value: str | None) -> str:
    """Return a canonical dataset ID, defaulting legacy metadata to 2009."""
    if value is None:
        return DEFAULT_DATASET
    key = str(value).strip().lower().replace("-", "").replace("_", "")
    try:
        return _ALIASES[key]
    except KeyError as exc:
        raise ValueError(
            f"Unknown dataset {value!r}; choose one of {', '.join(DATASET_CHOICES)}."
        ) from exc


def default_processed_dir(dataset: str, root: str | Path) -> Path:
    """Return the repository's conventional processed directory."""
    root = Path(root)
    dataset = normalise_dataset(dataset)
    if dataset == "assist2009":
        return root / "processed"
    if dataset == "synthetic5":
        return root / "processed" / "synthetic5" / "v0"
    return root / "processed" / dataset


def resolve_dataset_paths(
    dataset: str | None,
    root: str | Path,
    processed_dir: str | Path | None = None,
    pebg_path: str | Path | None = None,
) -> DatasetPaths:
    """Resolve dataset-local paths while respecting explicit path overrides."""
    canonical = normalise_dataset(dataset)
    processed = (
        Path(processed_dir)
        if processed_dir is not None
        else default_processed_dir(canonical, root)
    )
    pebg = Path(pebg_path) if pebg_path is not None else processed / "pebg_embeddings.pt"
    return DatasetPaths(canonical, processed, pebg)


def dataset_from_metadata(metadata: Mapping[str, Any] | None) -> str:
    """Infer a dataset from an artifact mapping; missing means legacy 2009."""
    if not metadata:
        return DEFAULT_DATASET

    direct = metadata.get("dataset")
    if direct is not None:
        return normalise_dataset(str(direct))

    for key in ("meta", "args"):
        nested = metadata.get(key)
        if isinstance(nested, Mapping) and nested.get("dataset") is not None:
            return normalise_dataset(str(nested["dataset"]))

    return DEFAULT_DATASET


def resolve_artifact_dataset(
    metadata: Mapping[str, Any] | None,
    requested: str | None = None,
    artifact_name: str = "artifact",
) -> str:
    """Infer dataset from metadata and reject an incompatible explicit choice."""
    inferred = dataset_from_metadata(metadata)
    if requested is None:
        return inferred
    requested_canonical = normalise_dataset(requested)
    if requested_canonical != inferred:
        raise ValueError(
            f"{artifact_name} is tagged for {inferred}, but "
            f"--dataset requested {requested_canonical}."
        )
    return inferred


def checkpoint_metadata(dataset: str, **extra: Any) -> dict[str, Any]:
    """Build the shape/data metadata block stored in new checkpoints."""
    return {"dataset": normalise_dataset(dataset), **extra}


def validate_processed_dataset(processed_dir: str | Path, dataset: str | None) -> None:
    """Validate a processed directory when its optional metadata file exists."""
    if dataset is None:
        return
    metadata_path = Path(processed_dir) / "dataset_metadata.json"
    if not metadata_path.exists():
        return  # Legacy/custom processed tables predate this metadata file.
    with metadata_path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    actual = dataset_from_metadata(metadata)
    requested = normalise_dataset(dataset)
    if actual != requested:
        raise ValueError(
            f"Processed data at {processed_dir} is tagged for {actual}, "
            f"not {requested}."
        )


def validate_data_metadata(
    artifact: Mapping[str, Any],
    loaded: Mapping[str, Any],
    artifact_name: str = "checkpoint",
) -> None:
    """Reject loading an artifact against a different processed vocabulary."""
    saved = artifact.get("meta")
    if not isinstance(saved, Mapping):
        return
    mismatches = []
    for key in ("num_questions", "num_kcs", "num_combos", "attr_dim"):
        if key in saved and key in loaded and int(saved[key]) != int(loaded[key]):
            mismatches.append(f"{key}: saved={saved[key]}, loaded={loaded[key]}")
    if "question_types" in saved and "question_types" in loaded:
        if list(saved["question_types"]) != list(loaded["question_types"]):
            mismatches.append("question_types vocabulary/order differs")
    if (
        "time_interval_encoding" in saved
        and "time_interval_encoding" in loaded
        and saved["time_interval_encoding"] != loaded["time_interval_encoding"]
    ):
        mismatches.append("time_interval_encoding differs")
    if mismatches:
        raise ValueError(
            f"{artifact_name} is incompatible with the selected processed data "
            f"({'; '.join(mismatches)})."
        )
