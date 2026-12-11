"""Tune, evaluate, and report the XKT/P-XKT Synthetic-5 benchmark.

Protocol
--------
* Variants 0--4: development variants used to select hyperparameters by mean
  validation global AUC.
* Variants 5--19: evaluation variants. Selected hyperparameters are frozen,
  and each variant uses its official 2,000 train / 2,000 test split.
* Response-time channels are disabled because Synthetic-5 contains no RT.
* Synthetic truth is never read by tuning or training. It is consumed only by
  the reporting command.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import logging
import multiprocessing as mp
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, pearsonr, spearmanr

from cv_ablate import (
    _normalise_model_config,
    _split_inner_train_val,
    _train_one_fold,
)
from cv_tune import (
    _json_default,
    _load_family,
    _load_pebg_config,
    _resolve_device,
    ensure_fold_pebg,
    train_one_fold,
)
from prepare_synthetic5 import parse_variants


ROOT = Path(__file__).resolve().parent
DEFAULT_PROCESSED_ROOT = ROOT / "processed" / "synthetic5"
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "synthetic5"
DEFAULT_PEBG_CONFIG = ROOT / "configs" / "pebg.json"
DEFAULT_SUITE = ROOT / "configs" / "synthetic5" / "mechanism_suite.json"
DEVELOPMENT_VARIANTS = tuple(range(5))
EVALUATION_VARIANTS = tuple(range(5, 20))
logger = logging.getLogger("synthetic5_benchmark")


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return payload


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)


def _variant_dir(processed_root: Path, variant: int) -> Path:
    path = processed_root / f"v{variant}"
    required = (
        "student_logs.csv",
        "questions.csv",
        "kcs.csv",
        "kc_combos.csv",
        "synthetic_truth.csv",
        "official_split.json",
        "dataset_metadata.json",
    )
    missing = [name for name in required if not (path / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Synthetic-5 variant {variant} is not prepared at {path}; "
            f"missing {', '.join(missing)}. Run prepare_synthetic5.py first."
        )
    metadata = _load_json(path / "dataset_metadata.json")
    if (
        metadata.get("dataset") != "synthetic5"
        or metadata.get("variant") != variant
    ):
        raise ValueError(
            f"{path} metadata does not identify Synthetic-5 variant {variant}."
        )
    return path


def _official_ids(processed_dir: Path) -> tuple[list[int], list[int]]:
    split = _load_json(processed_dir / "official_split.json")
    train_ids = sorted(int(value) for value in split["train_student_ids"])
    test_ids = sorted(int(value) for value in split["test_student_ids"])
    if set(train_ids) & set(test_ids):
        raise ValueError(f"{processed_dir}: official train/test sets overlap.")
    return train_ids, test_ids


def _synthetic_config(trial: Any, model_name: str) -> dict:
    """Use the real-data search space, excluding the unavailable RT weight."""
    cfg = {
        "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float(
            "weight_decay", 1e-6, 1e-4, log=True
        ),
        "c_theta": trial.suggest_categorical(
            "c_theta", [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
        ),
    }
    if model_name == "e-xkt":
        cfg.update(
            {
                "lambda_rt": 0.0,
                "lambda_item_disc_mean": trial.suggest_categorical(
                    "lambda_item_disc_mean", [0.005, 0.01, 0.05, 0.1]
                ),
                "lambda_difficulty_mean": 0.0,
                "lambda_kc_alignment": 0.0,
                "use_item_disc": True,
                "use_dina": True,
                "use_aux_time": False,
                "use_rt_in_amp": False,
                "use_engagement": True,
                "eng_hidden_dim": 64,
                "guess_ceiling": 0.15,
                "rpe_gradient_policy": "detached",
                "tanh_difficulty": False,
                "kc_attention_mode": "hard",
                "kc_recency_mode": "expert",
            }
        )
    else:
        cfg.update({"softmax_slp": False, "normalise_slp": False})
    return cfg


class _FrozenTrialParams:
    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params

    def suggest_float(self, name: str, *_args: Any, **_kwargs: Any) -> Any:
        return self.params[name]

    def suggest_categorical(self, name: str, _choices: Any) -> Any:
        return self.params[name]


def _mean_std(values: Iterable[float]) -> dict[str, Any] | None:
    array = np.asarray(
        [float(value) for value in values if value is not None], dtype=float
    )
    array = array[np.isfinite(array)]
    if not array.size:
        return None
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "values": array.tolist(),
    }


def _run_tuning_variant_job(job: dict[str, Any]) -> dict[str, Any]:
    """Train one development variant in a spawn-safe worker process."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    variant = int(job["variant"])
    device = _resolve_device(job["device"])
    XKT, get_dataloaders = _load_family(job["model_name"])
    logger.info("Tuning variant worker v%d using %s", variant, device)
    pebg_path = ensure_fold_pebg(
        processed_dir=job["processed_dir"],
        study_dir=job["study_dir"],
        model_name=job["model_name"],
        pool="development",
        fold_id=variant,
        train_ids=job["train_ids"],
        pebg_config=job["pebg_config"],
        device=device,
        seed=job["pebg_seed"],
        dataset="synthetic5",
    )
    metrics = train_one_fold(
        model_name=job["model_name"],
        XKT=XKT,
        get_dataloaders=get_dataloaders,
        processed_dir=job["processed_dir"],
        train_ids=job["train_ids"],
        val_ids=job["val_ids"],
        pebg_path=pebg_path,
        fold_dir=job["fold_dir"],
        cfg=job["cfg"],
        epochs=job["epochs"],
        batch_size=job["batch_size"],
        min_seq_len=50,
        max_seq_len=50,
        seed=job["train_seed"],
        device=device,
        dataset="synthetic5",
    )
    return {
        "variant": variant,
        "best_epoch": metrics["best_epoch"],
        **metrics["best_val_metrics"],
    }


def _prewarm_evaluation_pebg_job(job: dict[str, Any]) -> dict[str, Any]:
    """Create one unique evaluation PEBG cache before model jobs are queued."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    device = _resolve_device(job["device"])
    path = ensure_fold_pebg(
        processed_dir=job["processed_dir"],
        study_dir=job["run_dir"],
        model_name=job["model_name"],
        pool="evaluation",
        fold_id=job["variant"],
        train_ids=job["train_ids"],
        pebg_config=job["pebg_config"],
        device=device,
        seed=job["pebg_seed"],
        dataset="synthetic5",
    )
    return {
        "model_name": job["model_name"],
        "variant": int(job["variant"]),
        "pebg_path": str(path),
    }


def _run_evaluation_variant_job(job: dict[str, Any]) -> dict[str, Any]:
    """Train one frozen ablation/variant pair in an isolated worker."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    variant = int(job["variant"])
    device = _resolve_device(job["device"])
    XKT, get_dataloaders = _load_family(job["model_name"])
    logger.info(
        "Evaluation worker %s v%d using %s",
        job["ablation_id"],
        variant,
        device,
    )
    metrics = _train_one_fold(
        model_name=job["model_name"],
        XKT=XKT,
        get_dataloaders=get_dataloaders,
        processed_dir=job["processed_dir"],
        outer_train_ids=job["official_train"],
        test_ids=job["official_test"],
        pebg_path=Path(job["pebg_path"]),
        fold_dir=job["fold_dir"],
        cfg=job["cfg"],
        epochs=job["epochs"],
        batch_size=job["batch_size"],
        min_seq_len=50,
        max_seq_len=50,
        seed=job["train_seed"],
        inner_val_ratio=job["inner_val_ratio"],
        device=device,
        save_diagnostics=job["save_diagnostics"],
        dataset="synthetic5",
        inner_train_ids=job["inner_train"],
        val_ids=job["val_ids"],
    )
    return {
        "ablation_id": job["ablation_id"],
        "variant": variant,
        "metrics": metrics,
    }


def _run_worker_jobs(
    jobs: list[dict[str, Any]],
    worker,
    variant_workers: int,
) -> list[dict[str, Any]]:
    """Run jobs sequentially or through a dynamic spawn-based process queue."""

    if not jobs:
        return []
    if variant_workers <= 1:
        return [worker(job) for job in jobs]
    max_workers = min(variant_workers, len(jobs))
    context = mp.get_context("spawn")
    results = []
    with ProcessPoolExecutor(
        max_workers=max_workers, mp_context=context
    ) as executor:
        futures = [executor.submit(worker, job) for job in jobs]
        for future in as_completed(futures):
            results.append(future.result())
    return results


def _evaluation_variant_row(variant: int, metrics: dict[str, Any]) -> dict[str, Any]:
    test = metrics["test_metrics"]
    return {
        "variant": int(variant),
        "best_epoch": metrics["best_epoch"],
        "auc_global": test["auc_global"],
        "auc_macro": test["auc_macro"],
        "log_loss": test["loss"],
        "brier": test["brier"],
        "diagnostics": metrics.get("diagnostics"),
    }


def tune(args: argparse.Namespace) -> Path:
    try:
        import optuna
    except ImportError as exc:
        raise SystemExit("optuna is not installed. Install requirements.txt.") from exc

    variants = parse_variants(args.variants)
    invalid = sorted(set(variants) - set(DEVELOPMENT_VARIANTS))
    if invalid and not args.allow_evaluation_variants:
        raise ValueError(
            f"Tuning is restricted to development variants 0--4; received {invalid}. "
            "Use --allow-evaluation-variants only for an explicitly labelled sensitivity run."
        )

    study_dir = args.output_root / "studies" / args.study_name
    study_dir.mkdir(parents=True, exist_ok=True)
    storage_uri = "sqlite:///" + str((study_dir / "study.db").resolve()).replace(
        "\\", "/"
    )
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage_uri,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=args.seed),
    )
    pebg_config = _load_pebg_config(args.pebg_config, args.pebg_epochs)

    metadata = {
        "version": 1,
        "dataset": "synthetic5",
        "model": args.model,
        "study_name": args.study_name,
        "development_variants": variants,
        "objective": "mean validation global AUC across development variants",
        "truth_used_for_selection": False,
        "official_test_students_used_for_selection": False,
        "search_dimensions": (
            ["lr", "weight_decay", "c_theta", "lambda_item_disc_mean"]
            if args.model == "e-xkt"
            else ["lr", "weight_decay", "c_theta"]
        ),
        "response_time_policy": {
            "available": False,
            "lambda_rt": 0.0,
            "use_aux_time": False,
            "use_rt_in_amp": False,
        },
        "processed_root": str(args.processed_root),
        "n_trials_target": args.n_trials,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "inner_val_ratio": args.inner_val_ratio,
        "seed": args.seed,
        "device": args.device,
        "variant_workers": args.variant_workers,
        "pebg_config": pebg_config,
    }
    metadata_path = study_dir / "run_metadata.json"
    if metadata_path.exists():
        existing = _load_json(metadata_path)
        stable_keys = (
            "dataset",
            "model",
            "study_name",
            "development_variants",
            "objective",
            "search_dimensions",
            "response_time_policy",
            "processed_root",
            "epochs",
            "batch_size",
            "inner_val_ratio",
            "seed",
            "pebg_config",
        )
        mismatches = [
            key for key in stable_keys if existing.get(key) != metadata.get(key)
        ]
        if mismatches:
            raise ValueError(
                f"Cannot resume study {args.study_name!r} with changed protocol "
                f"fields: {', '.join(mismatches)}. Use a new --study-name."
            )
    _save_json(metadata_path, metadata)

    def objective(trial: Any) -> float:
        cfg = _synthetic_config(trial, args.model)
        trial_dir = study_dir / "runs" / f"trial_{trial.number:04d}"
        _save_json(trial_dir / "trial_config.json", cfg)
        jobs: list[dict[str, Any]] = []
        for variant in variants:
            processed_dir = _variant_dir(args.processed_root, variant)
            official_train, _ = _official_ids(processed_dir)
            inner_train, val_ids = _split_inner_train_val(
                official_train,
                args.inner_val_ratio,
                args.seed + variant,
            )
            jobs.append(
                {
                    "variant": variant,
                    "model_name": args.model,
                    "processed_dir": processed_dir,
                    "study_dir": study_dir,
                    "train_ids": inner_train,
                    "val_ids": val_ids,
                    "pebg_config": pebg_config,
                    "pebg_seed": args.seed + variant,
                    "fold_dir": trial_dir / f"v{variant}",
                    "cfg": cfg,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "train_seed": args.seed + trial.number * 100 + variant,
                    "device": args.device,
                }
            )
        logger.info(
            "Trial %d running %d variants with %d worker process(es)",
            trial.number,
            len(jobs),
            min(args.variant_workers, len(jobs)),
        )
        results = sorted(
            _run_worker_jobs(
                jobs,
                _run_tuning_variant_job,
                args.variant_workers,
            ),
            key=lambda row: row["variant"],
        )
        for step, _ in enumerate(results, start=1):
            trial.report(
                float(np.mean([row["auc_global"] for row in results[:step]])),
                step=step,
            )
        summary = {
            "mean_auc_global": float(
                np.mean([row["auc_global"] for row in results])
            ),
            "std_auc_global": float(
                np.std([row["auc_global"] for row in results])
            ),
            "variants": results,
        }
        _save_json(trial_dir / "trial_metrics.json", summary)
        trial.set_user_attr("variant_metrics", results)
        return summary["mean_auc_global"]

    remaining = max(args.n_trials - len(study.trials), 0)
    logger.info(
        "Synthetic-5 %s tuning: target=%d existing=%d remaining=%d",
        args.model,
        args.n_trials,
        len(study.trials),
        remaining,
    )
    if remaining:
        study.optimize(objective, n_trials=remaining)
    if not study.trials:
        raise RuntimeError("The tuning study contains no trials.")

    resolved = _synthetic_config(
        _FrozenTrialParams(study.best_params), args.model
    )
    payload = {
        **metadata,
        "best_trial": study.best_trial.number,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "resolved_config": resolved,
        "study_dir": str(study_dir),
    }
    best_path = study_dir / "best_config.json"
    _save_json(best_path, payload)
    index_dir = args.output_root / "best_configs"
    _save_json(index_dir / f"{args.study_name}_best.json", payload)
    logger.info("Best configuration: %s", best_path)
    return best_path


def _validate_synthetic_config(model_name: str, cfg: dict, label: str) -> dict:
    cfg = _normalise_model_config(model_name, cfg)
    if model_name == "e-xkt":
        forbidden = [
            name
            for name in ("use_aux_time", "use_rt_in_amp")
            if bool(cfg[name])
        ]
        if float(cfg["lambda_rt"]) != 0.0 or forbidden:
            raise ValueError(
                f"{label}: Synthetic-5 has no response time; lambda_rt must be "
                f"0 and RT channels disabled (invalid: {forbidden})."
            )
        if cfg["kc_recency_mode"] == "inferred" and cfg["kc_attention_mode"] != "soft":
            raise ValueError(f"{label}: inferred recency requires soft attention.")
        if float(cfg["lambda_kc_alignment"]) < 0.0:
            raise ValueError(f"{label}: lambda_kc_alignment must be non-negative.")
    return cfg


def _merge_suite_definitions(existing: dict, incoming: dict) -> dict:
    """Append new suite entries while rejecting changed definitions by ID."""
    existing_ablations = existing.get("ablations", [])
    incoming_ablations = incoming.get("ablations", [])
    merged = list(existing_ablations)
    by_id = {str(row["id"]): row for row in existing_ablations}
    for row in incoming_ablations:
        ablation_id = str(row["id"])
        if ablation_id in by_id:
            if by_id[ablation_id] != row:
                raise ValueError(
                    f"Synthetic configuration {ablation_id!r} already exists "
                    "with a different definition. Use a new --tag."
                )
            continue
        merged.append(row)
        by_id[ablation_id] = row
    return {
        **existing,
        **{key: value for key, value in incoming.items() if key != "ablations"},
        "version": max(int(existing.get("version", 1)), int(incoming.get("version", 1))),
        "ablations": merged,
    }


def _select_ablations(
    ablations: list[dict[str, Any]],
    include: list[str],
    exclude: list[str],
) -> list[dict[str, Any]]:
    selected = list(ablations)
    if include:
        selected = [
            row
            for row in selected
            if any(fnmatch.fnmatch(str(row["id"]), pattern) for pattern in include)
        ]
    if exclude:
        selected = [
            row
            for row in selected
            if not any(fnmatch.fnmatch(str(row["id"]), pattern) for pattern in exclude)
        ]
    return selected


def evaluate(args: argparse.Namespace) -> Path:
    # Store and compare a canonical path so an existing run created with
    # /workspace/processed/synthetic5 can be safely resumed using the equivalent
    # relative path processed/synthetic5 (and vice versa).
    args.processed_root = args.processed_root.resolve()
    variants = parse_variants(args.variants)
    invalid = sorted(set(variants) - set(EVALUATION_VARIANTS))
    if invalid and not args.allow_development_variants:
        raise ValueError(
            f"Final evaluation is restricted to variants 5--19; received {invalid}. "
            "Use --allow-development-variants only for a labelled smoke/sensitivity run."
        )
    suite = _load_json(args.suite)
    incoming_ablations = suite.get("ablations")
    if not isinstance(incoming_ablations, list) or not incoming_ablations:
        raise ValueError(f"{args.suite} contains no ablations.")
    best = {
        "xkt": _load_json(args.xkt_best_config),
        "e-xkt": _load_json(args.exkt_best_config),
    }
    for model_name, payload in best.items():
        if payload.get("dataset") != "synthetic5" or payload.get("model") != model_name:
            raise ValueError(
                f"Best config for {model_name} is not a matching Synthetic-5 artifact."
            )

    run_dir = args.output_root / "runs" / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    pebg_config = _load_pebg_config(args.pebg_config, args.pebg_epochs)
    run_metadata = {
            "version": 2,
            "dataset": "synthetic5",
            "tag": args.tag,
            "protocol": "frozen_configuration_official_train_test",
            "evaluation_variants": variants,
            "development_variants_used": bool(invalid),
            "suite": str(args.suite),
            "xkt_best_config": str(args.xkt_best_config),
            "exkt_best_config": str(args.exkt_best_config),
            "processed_root": str(args.processed_root),
            "truth_used_for_training_or_checkpoint_selection": False,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "inner_val_ratio": args.inner_val_ratio,
            "seed": args.seed,
            "device": args.device,
            "variant_workers": args.variant_workers,
            "diagnostics": args.diagnostics,
            "pebg_config": pebg_config,
            "suite_definition": suite,
            "xkt_selection": {
                key: best["xkt"].get(key)
                for key in (
                    "study_name",
                    "best_trial",
                    "best_params",
                    "resolved_config",
                )
            },
            "exkt_selection": {
                key: best["e-xkt"].get(key)
                for key in (
                    "study_name",
                    "best_trial",
                    "best_params",
                    "resolved_config",
                )
            },
        }
    run_metadata_path = run_dir / "run_metadata.json"
    if run_metadata_path.exists():
        existing = _load_json(run_metadata_path)
        stable_keys = (
            "dataset",
            "protocol",
            "evaluation_variants",
            "development_variants_used",
            "xkt_selection",
            "exkt_selection",
            "processed_root",
            "epochs",
            "batch_size",
            "inner_val_ratio",
            "seed",
            "diagnostics",
            "pebg_config",
        )
        mismatches = [
            key for key in stable_keys if existing.get(key) != run_metadata.get(key)
        ]
        if mismatches:
            raise ValueError(
                f"Run tag {args.tag!r} already exists with changed protocol "
                f"fields: {', '.join(mismatches)}. Use a new --tag."
            )
        merged_suite = _merge_suite_definitions(
            existing.get("suite_definition", {"version": 1, "ablations": []}),
            suite,
        )
        run_metadata = {
            **existing,
            **run_metadata,
            "suite_definition": merged_suite,
            "append_history": [
                *existing.get("append_history", []),
                {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "suite": str(args.suite),
                    "include": args.include,
                    "exclude": args.exclude,
                },
            ],
        }
    else:
        run_metadata["append_history"] = [
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "suite": str(args.suite),
                "include": args.include,
                "exclude": args.exclude,
            }
        ]
    _save_json(run_metadata_path, run_metadata)
    merged_suite = run_metadata["suite_definition"]
    _save_json(run_dir / "mechanism_suite_snapshot.json", merged_suite)

    ablations = _select_ablations(
        incoming_ablations, args.include, args.exclude
    )
    if not ablations:
        raise ValueError(
            "No synthetic configurations match the requested include/exclude filters."
        )

    ablation_specs: list[dict[str, Any]] = []
    for ablation in ablations:
        ablation_id = str(ablation["id"])
        model_name = str(ablation["model"])
        if model_name not in best:
            raise ValueError(f"{ablation_id}: unknown model {model_name!r}.")
        cfg = dict(best[model_name]["resolved_config"])
        cfg.update(ablation.get("overrides", {}))
        cfg = _validate_synthetic_config(model_name, cfg, ablation_id)
        _save_json(run_dir / "configs" / f"{ablation_id}.json", cfg)
        ablation_specs.append(
            {
                "ablation_id": ablation_id,
                "model_name": model_name,
                "description": ablation.get("description", ""),
                "cfg": cfg,
            }
        )

    split_cache: dict[int, dict[str, Any]] = {}
    for variant in variants:
        processed_dir = _variant_dir(args.processed_root, variant)
        official_train, official_test = _official_ids(processed_dir)
        inner_train, val_ids = _split_inner_train_val(
            official_train,
            args.inner_val_ratio,
            args.seed + variant,
        )
        split_cache[variant] = {
            "processed_dir": processed_dir,
            "official_train": official_train,
            "official_test": official_test,
            "inner_train": inner_train,
            "val_ids": val_ids,
        }

    results_by_ablation: dict[str, dict[int, dict[str, Any]]] = {
        spec["ablation_id"]: {} for spec in ablation_specs
    }
    pending_jobs: list[dict[str, Any]] = []
    cache_jobs: dict[tuple[str, int], dict[str, Any]] = {}
    for spec in ablation_specs:
        ablation_id = spec["ablation_id"]
        model_name = spec["model_name"]
        cfg = spec["cfg"]
        for variant in variants:
            fold_dir = run_dir / "variants" / f"v{variant}" / ablation_id
            metrics_path = fold_dir / "fold_metrics.json"
            config_path = fold_dir / "fold_config.json"
            reusable_config = config_path.exists() and _normalise_model_config(
                model_name, _load_json(config_path)
            ) == cfg
            if metrics_path.exists() and reusable_config and (
                args.diagnostics == "none"
                or (fold_dir / "diagnostics.pkl").exists()
            ):
                metrics = _load_json(metrics_path)
                logger.info("Reusing %s variant %d", ablation_id, variant)
                results_by_ablation[ablation_id][variant] = (
                    _evaluation_variant_row(variant, metrics)
                )
            else:
                split = split_cache[variant]
                cache_key = (model_name, variant)
                cache_jobs.setdefault(
                    cache_key,
                    {
                        "model_name": model_name,
                        "variant": variant,
                        "processed_dir": split["processed_dir"],
                        "run_dir": run_dir,
                        "train_ids": split["inner_train"],
                        "pebg_config": pebg_config,
                        "pebg_seed": args.seed + variant,
                        "device": args.device,
                    },
                )
                pending_jobs.append(
                    {
                        "ablation_id": ablation_id,
                        "model_name": model_name,
                        "variant": variant,
                        "processed_dir": split["processed_dir"],
                        "official_train": split["official_train"],
                        "official_test": split["official_test"],
                        "inner_train": split["inner_train"],
                        "val_ids": split["val_ids"],
                        "fold_dir": fold_dir,
                        "cfg": cfg,
                        "epochs": args.epochs,
                        "batch_size": args.batch_size,
                        "train_seed": args.seed + variant,
                        "inner_val_ratio": args.inner_val_ratio,
                        "device": args.device,
                        "save_diagnostics": args.diagnostics == "full",
                    }
                )

    if cache_jobs:
        logger.info(
            "Preparing %d unique PEBG caches with %d worker process(es)",
            len(cache_jobs),
            min(args.variant_workers, len(cache_jobs)),
        )
        cache_results = _run_worker_jobs(
            list(cache_jobs.values()),
            _prewarm_evaluation_pebg_job,
            args.variant_workers,
        )
        pebg_paths = {
            (row["model_name"], row["variant"]): row["pebg_path"]
            for row in cache_results
        }
        for job in pending_jobs:
            job["pebg_path"] = pebg_paths[(job["model_name"], job["variant"])]

    if pending_jobs:
        logger.info(
            "Running %d unfinished ablation/variant jobs with %d worker process(es)",
            len(pending_jobs),
            min(args.variant_workers, len(pending_jobs)),
        )
        completed = _run_worker_jobs(
            pending_jobs,
            _run_evaluation_variant_job,
            args.variant_workers,
        )
        for result in completed:
            results_by_ablation[result["ablation_id"]][result["variant"]] = (
                _evaluation_variant_row(result["variant"], result["metrics"])
            )

    summaries: list[dict[str, Any]] = []
    for spec in ablation_specs:
        ablation_id = spec["ablation_id"]
        variant_rows = [
            results_by_ablation[ablation_id][variant] for variant in variants
        ]
        summary = {
            "ablation_id": ablation_id,
            "model": spec["model_name"],
            "description": spec["description"],
            "config": spec["cfg"],
            "auc_global": _mean_std(row["auc_global"] for row in variant_rows),
            "auc_macro": _mean_std(row["auc_macro"] for row in variant_rows),
            "log_loss": _mean_std(row["log_loss"] for row in variant_rows),
            "brier": _mean_std(row["brier"] for row in variant_rows),
            "variants": variant_rows,
        }
        summaries.append(summary)
        _save_json(run_dir / "summaries" / f"{ablation_id}.json", summary)
        logger.info(
            "%s complete: AUC %.4f +/- %.4f",
            ablation_id,
            summary["auc_global"]["mean"],
            summary["auc_global"]["std"],
        )
    summary_path = run_dir / "summary_metrics.json"
    existing_runs: list[dict[str, Any]] = []
    if summary_path.exists():
        existing_payload = _load_json(summary_path)
        if isinstance(existing_payload.get("runs"), list):
            existing_runs = existing_payload["runs"]
    existing_ids = {
        str(row.get("ablation_id"))
        for row in existing_runs
        if row.get("ablation_id") is not None
    }
    appended = [
        row for row in summaries if str(row["ablation_id"]) not in existing_ids
    ]
    _save_json(summary_path, {"runs": [*existing_runs, *appended]})
    return run_dir


def _safe_corr(x: np.ndarray, y: np.ndarray, method: str) -> float | None:
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return None
    if method == "pearson":
        value = pearsonr(x, y)[0]
    elif method == "spearman":
        value = spearmanr(x, y)[0]
    else:
        value = kendalltau(x, y)[0]
    return float(value) if np.isfinite(value) else None


def _ece(targets: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for index in range(bins):
        if index == bins - 1:
            mask = (probabilities >= edges[index]) & (
                probabilities <= edges[index + 1]
            )
        else:
            mask = (probabilities >= edges[index]) & (
                probabilities < edges[index + 1]
            )
        if mask.any():
            result += float(mask.mean()) * abs(
                float(targets[mask].mean()) - float(probabilities[mask].mean())
            )
    return result


def _analyse_diagnostics(
    diagnostics_path: Path,
    truth: pd.DataFrame,
    model_name: str,
    config: dict,
    processed_dir: Path | None = None,
) -> dict:
    with diagnostics_path.open("rb") as handle:
        payload = pickle.load(handle)
    records = payload["records"]
    qids = np.concatenate([np.asarray(row["q_ids"], dtype=int) for row in records])
    targets = np.concatenate(
        [np.asarray(row["actual_response"], dtype=float) for row in records]
    )
    probabilities = np.concatenate(
        [np.asarray(row["pred_response"], dtype=float) for row in records]
    )
    difficulty = np.concatenate(
        [np.asarray(row["difficulty"], dtype=float) for row in records]
    )
    true_kc = truth.set_index("question_id")["true_kc_id"].to_dict()
    true_beta = truth.set_index("question_id")["true_item_difficulty"]

    item_rows = []
    for question_id in sorted(np.unique(qids)):
        values = difficulty[qids == question_id]
        item_rows.append(
            {
                "question_id": int(question_id),
                "predicted_difficulty_mean": float(values.mean()),
                "predicted_difficulty_sd": float(values.std()),
            }
        )
    item_frame = pd.DataFrame(item_rows).set_index("question_id")
    aligned = item_frame.join(true_beta.rename("true_item_difficulty"))
    aligned = aligned.join(
        truth.set_index("question_id")["true_kc_id"].rename("true_kc_id")
    )
    predicted = aligned["predicted_difficulty_mean"].to_numpy()
    actual = aligned["true_item_difficulty"].to_numpy()

    result: dict[str, Any] = {
        "accuracy": float(np.mean((probabilities >= 0.5) == targets)),
        "ece_10": _ece(targets, probabilities),
        "difficulty_pearson": _safe_corr(predicted, actual, "pearson"),
        "difficulty_spearman": _safe_corr(predicted, actual, "spearman"),
        "difficulty_kendall": _safe_corr(predicted, actual, "kendall"),
        "difficulty_conditional_sd_mean": float(
            item_frame["predicted_difficulty_sd"].mean()
        ),
        "difficulty_conditional_sd_p95": float(
            item_frame["predicted_difficulty_sd"].quantile(0.95)
        ),
    }
    within_kc_rows: list[dict[str, Any]] = []
    for kc_id, group in aligned.groupby("true_kc_id"):
        within_predicted = group["predicted_difficulty_mean"].to_numpy(dtype=float)
        within_actual = group["true_item_difficulty"].to_numpy(dtype=float)
        within_kc_rows.append(
            {
                "true_kc_id": int(kc_id),
                "n_items": int(len(group)),
                "difficulty_spearman": _safe_corr(
                    within_predicted, within_actual, "spearman"
                ),
                "difficulty_kendall": _safe_corr(
                    within_predicted, within_actual, "kendall"
                ),
            }
        )
    defined_spearman = [
        row["difficulty_spearman"]
        for row in within_kc_rows
        if row["difficulty_spearman"] is not None
    ]
    defined_kendall = [
        row["difficulty_kendall"]
        for row in within_kc_rows
        if row["difficulty_kendall"] is not None
    ]
    result.update(
        {
            "difficulty_within_kc_spearman_macro": (
                float(np.mean(defined_spearman)) if defined_spearman else None
            ),
            "difficulty_within_kc_kendall_macro": (
                float(np.mean(defined_kendall)) if defined_kendall else None
            ),
            "difficulty_within_kc_defined_spearman": len(defined_spearman),
            "difficulty_within_kc_total": len(within_kc_rows),
            "difficulty_within_kc_rows": within_kc_rows,
        }
    )
    if processed_dir is not None:
        split_path = diagnostics_path.parent / "student_split.json"
        if split_path.exists():
            diagnostic_split = _load_json(split_path)
            rate_student_ids = [
                int(value)
                for value in diagnostic_split.get("inner_train_ids", [])
            ]
            rate_source = "model_inner_train_students"
        else:
            rate_student_ids, _ = _official_ids(processed_dir)
            rate_source = "official_train_students_fallback"
        if not rate_student_ids:
            raise ValueError(
                f"No training students available for item-rate baseline at "
                f"{diagnostics_path}."
            )
        logs = pd.read_csv(
            processed_dir / "student_logs.csv",
            usecols=["student_id", "question_id", "correct"],
        )
        train_rates = (
            logs[logs["student_id"].isin(rate_student_ids)]
            .groupby("question_id")["correct"]
            .mean()
        )
        baseline = aligned.join(
            train_rates.rename("train_item_correct_rate"), how="left"
        )
        rate = baseline["train_item_correct_rate"].to_numpy(dtype=float)
        # A declared 3PL-inspired proxy: remove the known 0.25 guessing floor,
        # convert the remainder to logits, and reverse the sign so larger means
        # harder. It is only a descriptive baseline because students learn
        # during the fixed sequence and their generating abilities are hidden.
        adjusted = np.clip((rate - 0.25) / 0.75, 1e-5, 1.0 - 1e-5)
        rate_difficulty_proxy = -np.log(adjusted / (1.0 - adjusted))
        proxy_pearson = _safe_corr(
            rate_difficulty_proxy, actual, "pearson"
        )
        proxy_spearman = _safe_corr(
            rate_difficulty_proxy, actual, "spearman"
        )
        result.update(
            {
                "train_item_rate_proxy_pearson": proxy_pearson,
                "train_item_rate_proxy_spearman": proxy_spearman,
                "train_item_rate_proxy_source": rate_source,
                "difficulty_pearson_increment_over_item_rate_proxy": (
                    result["difficulty_pearson"] - proxy_pearson
                    if result["difficulty_pearson"] is not None
                    and proxy_pearson is not None
                    else None
                ),
                "difficulty_spearman_increment_over_item_rate_proxy": (
                    result["difficulty_spearman"] - proxy_spearman
                    if result["difficulty_spearman"] is not None
                    and proxy_spearman is not None
                    else None
                ),
            }
        )

    routing_mass: list[np.ndarray] = []
    routing_top1: list[np.ndarray] = []
    target_delta: list[np.ndarray] = []
    off_delta: list[np.ndarray] = []
    delta_top1: list[np.ndarray] = []
    target_delta_correct: list[np.ndarray] = []
    target_delta_incorrect: list[np.ndarray] = []
    opportunity_correlations: list[float] = []
    for record in records:
        record_qids = np.asarray(record["q_ids"], dtype=int)
        concepts = np.asarray([true_kc[int(qid)] for qid in record_qids])
        responses = np.asarray(record["actual_response"], dtype=float)
        alpha = np.asarray(record["alpha"], dtype=float)
        # Original XKT may expose positive, unnormalised exp scores, whereas
        # P-XKT exposes softmax weights. Convert both to an attention share
        # solely for the routing diagnostic; do not alter model predictions.
        alpha_total = alpha.sum(axis=1, keepdims=True)
        alpha_share = np.divide(
            alpha,
            alpha_total,
            out=np.zeros_like(alpha),
            where=alpha_total > 0.0,
        )
        routing_mass.append(alpha_share[np.arange(len(alpha_share)), concepts])
        routing_top1.append(np.argmax(alpha_share, axis=1) == concepts)

        mastery = np.asarray(record["mastery_raw"], dtype=float)
        prior_opportunities = np.zeros(len(concepts), dtype=float)
        counts = np.zeros(mastery.shape[1], dtype=float)
        for timestep, concept in enumerate(concepts):
            prior_opportunities[timestep] = counts[concept]
            counts[concept] += 1.0
        for concept in np.unique(concepts):
            concept_mask = concepts == concept
            if concept_mask.sum() >= 3:
                correlation = _safe_corr(
                    prior_opportunities[concept_mask],
                    mastery[concept_mask, concept],
                    "spearman",
                )
                if correlation is not None:
                    opportunity_correlations.append(correlation)
        if len(mastery) > 1:
            delta = mastery[1:] - mastery[:-1]
            practiced = concepts[:-1]
            targeted = delta[np.arange(len(delta)), practiced]
            target_delta.append(targeted)
            if (responses[:-1] >= 0.5).any():
                target_delta_correct.append(targeted[responses[:-1] >= 0.5])
            if (responses[:-1] < 0.5).any():
                target_delta_incorrect.append(targeted[responses[:-1] < 0.5])
            off_mask = np.ones(delta.shape, dtype=bool)
            off_mask[np.arange(len(delta)), practiced] = False
            off_delta.append(np.abs(delta[off_mask]))
            delta_top1.append(np.argmax(np.abs(delta), axis=1) == practiced)

    routing_mass_array = np.concatenate(routing_mass)
    result.update(
        {
            "routing_true_kc_mass_mean": float(routing_mass_array.mean()),
            "routing_true_kc_mass_p05": float(
                np.percentile(routing_mass_array, 5)
            ),
            "routing_top1_accuracy": float(np.concatenate(routing_top1).mean()),
                "routing_evidence_type": (
                    "constraint_satisfaction"
                    if config.get("kc_attention_mode", "hard") == "hard"
                    else (
                        "soft_attention_with_alignment_supervision"
                        if float(config.get("lambda_kc_alignment", 0.0)) > 0
                        else "unrestricted_soft_attention_tag_informed_features"
                    )
                ),
        }
    )
    if target_delta:
        target = np.concatenate(target_delta)
        off = np.concatenate(off_delta)
        result.update(
            {
                "mastery_practised_kc_delta_mean": float(target.mean()),
                "mastery_practised_kc_abs_delta_mean": float(np.abs(target).mean()),
                "mastery_practised_kc_positive_delta_rate": float(
                    np.mean(target > 0.0)
                ),
                "mastery_off_kc_abs_delta_mean": float(off.mean()),
                "mastery_update_specificity_ratio": float(
                    np.abs(target).mean() / max(off.mean(), 1e-12)
                ),
                "mastery_delta_top1_kc_accuracy": float(
                    np.concatenate(delta_top1).mean()
                ),
            }
        )
        if target_delta_correct:
            result["mastery_practised_kc_delta_correct_mean"] = float(
                np.concatenate(target_delta_correct).mean()
            )
        if target_delta_incorrect:
            result["mastery_practised_kc_delta_incorrect_mean"] = float(
                np.concatenate(target_delta_incorrect).mean()
            )
        if target_delta_correct and target_delta_incorrect:
            result["mastery_correct_incorrect_delta_gap"] = float(
                result["mastery_practised_kc_delta_correct_mean"]
                - result["mastery_practised_kc_delta_incorrect_mean"]
            )
    if opportunity_correlations:
        result["mastery_opportunity_spearman_mean"] = float(
            np.mean(opportunity_correlations)
        )
        result["mastery_opportunity_spearman_sd"] = float(
            np.std(opportunity_correlations)
        )

    if model_name == "e-xkt":
        item_disc = np.concatenate(
            [np.asarray(row["item_disc"], dtype=float) for row in records]
        )
        guess = np.concatenate(
            [np.asarray(row["g_guess"], dtype=float) for row in records]
        )
        guess_ceiling = float(config.get("guess_ceiling", 0.15))
        result.update(
            {
                "item_discrimination_mean": float(item_disc.mean()),
                "item_discrimination_mae_from_true_1": float(
                    np.abs(item_disc - 1.0).mean()
                ),
                "guess_mean": float(guess.mean()),
                "guess_ceiling": guess_ceiling,
                "guess_mae_from_true_0_25": float(
                    np.abs(guess - 0.25).mean()
                ),
                "guess_interpretation": (
                    "disabled_not_an_estimate"
                    if not config.get("use_dina", True)
                    else (
                        "ceiling_below_true_0_25"
                        if guess_ceiling < 0.25
                        else "ceiling_includes_true_0_25"
                    )
                ),
            }
        )
    return result


def report(args: argparse.Namespace) -> Path:
    run_dir = args.run_dir
    summary = _load_json(run_dir / "summary_metrics.json")
    rows: list[dict] = []
    recovery_rows: list[dict] = []
    within_kc_rows: list[dict] = []
    for run in summary["runs"]:
        for variant_row in run["variants"]:
            row = {
                "ablation_id": run["ablation_id"],
                "model": run["model"],
                "variant": int(variant_row["variant"]),
                "auc_global": variant_row["auc_global"],
                "auc_macro": variant_row["auc_macro"],
                "log_loss": variant_row["log_loss"],
                "brier": variant_row["brier"],
            }
            rows.append(row)
            diagnostics = variant_row.get("diagnostics")
            if diagnostics and Path(diagnostics).exists():
                truth = pd.read_csv(
                    args.processed_root
                    / f"v{int(variant_row['variant'])}"
                    / "synthetic_truth.csv"
                )
                analysis = _analyse_diagnostics(
                    Path(diagnostics),
                    truth,
                    run["model"],
                    run["config"],
                    args.processed_root
                    / f"v{int(variant_row['variant'])}",
                )
                for within_row in analysis.pop("difficulty_within_kc_rows", []):
                    within_kc_rows.append({**row, **within_row})
                recovery_rows.append({**row, **analysis})
    metrics_frame = pd.DataFrame(rows)
    metrics_path = run_dir / "predictive_metrics.csv"
    metrics_frame.to_csv(metrics_path, index=False)
    recovery_frame = pd.DataFrame(recovery_rows)
    recovery_path = run_dir / "interpretability_recovery.csv"
    recovery_frame.to_csv(recovery_path, index=False)
    within_kc_path = run_dir / "within_kc_difficulty_recovery.csv"
    pd.DataFrame(within_kc_rows).to_csv(within_kc_path, index=False)

    aggregate_rows: list[dict] = []
    combined = recovery_frame if not recovery_frame.empty else metrics_frame
    numeric_columns = [
        column
        for column in combined.columns
        if column not in {"ablation_id", "model", "variant", "routing_evidence_type", "guess_interpretation"}
        and pd.api.types.is_numeric_dtype(combined[column])
    ]
    for (ablation_id, model), group in combined.groupby(["ablation_id", "model"]):
        aggregate: dict[str, Any] = {
            "ablation_id": ablation_id,
            "model": model,
            "n_variants": int(group["variant"].nunique()),
        }
        for column in numeric_columns:
            aggregate[f"{column}_mean"] = float(group[column].mean())
            aggregate[f"{column}_sd"] = float(group[column].std(ddof=0))
        aggregate_rows.append(aggregate)
    aggregate_frame = pd.DataFrame(aggregate_rows)
    aggregate_path = run_dir / "benchmark_summary.csv"
    aggregate_frame.to_csv(aggregate_path, index=False)

    lines = [
        "# Synthetic-5 benchmark report",
        "",
        "This report uses the official fixed 2,000-student training and "
        "2,000-student test split in every evaluation variant. Hyperparameters "
        "were frozen after development variants 0--4; variants 5--19 are the "
        "primary evaluation replicates.",
        "",
        "## Interpretation boundary",
        "",
        "The public release exposes item concept IDs and generating item "
        "difficulty, and the paper states fixed guessing (0.25) and unit "
        "discrimination. It does **not** expose each student's initial latent "
        "ability or complete generating ability trajectory. Accordingly, this "
        "report performs item-parameter recovery, KC-routing checks, and "
        "practice-update specificity checks; it does not relabel an indirect "
        "opportunity-count association as student-ability parameter recovery.",
        "",
        "Hard-routing KC scores measure enforcement of the supplied tag and are "
        "not discovery evidence. Unrestricted soft routing removes the direct "
        "attention-alignment constraint, but question-combination features and "
        "PEBG remain tag-informed; it therefore tests routing freedom, not "
        "fully label-free concept discovery. Aligned soft routing is supervised "
        "constraint satisfaction.",
        "",
        "Difficulty recovery is compared with a train-only item-correctness "
        "proxy. This is essential because train-derived item correctness is an "
        "XKT/P-XKT attribute and a PEBG training target; learned difficulty "
        "must not receive independent-recovery credit merely for preserving "
        "that input ranking.",
        "",
        "The original P-XKT configurations cap the DINA guess head at 0.15 "
        "while the Synthetic-5 generator uses 0.25. Wider-ceiling sensitivity "
        "configurations use 0.5. The comparison tests this known mismatch but "
        "does not assume that allowing 0.25 guarantees its recovery.",
        "",
        "## Aggregate results",
        "",
    ]
    if aggregate_frame.empty:
        lines.append(
            "Interpretability diagnostics were not saved. Re-run evaluation "
            "with `--diagnostics full` to produce recovery metrics."
        )
    else:
        display_columns = [
            column
            for column in (
                "ablation_id",
                "auc_global_mean",
                "log_loss_mean",
                "brier_mean",
                "difficulty_spearman_mean",
                "train_item_rate_proxy_spearman_mean",
                "difficulty_spearman_increment_over_item_rate_proxy_mean",
                "difficulty_within_kc_spearman_macro_mean",
                "difficulty_conditional_sd_mean_mean",
                "routing_true_kc_mass_mean_mean",
                "mastery_update_specificity_ratio_mean",
                "mastery_opportunity_spearman_mean_mean",
                "item_discrimination_mae_from_true_1_mean",
            )
            if column in aggregate_frame
        ]
        display = aggregate_frame[display_columns].copy()
        headers = [str(column) for column in display.columns]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")
        for values in display.itertuples(index=False, name=None):
            formatted = []
            for value in values:
                if isinstance(value, (float, np.floating)):
                    formatted.append(f"{float(value):.4f}")
                else:
                    formatted.append(str(value))
            lines.append("| " + " | ".join(formatted) + " |")
    lines.extend(
        [
            "",
            "Machine-readable outputs:",
            "",
            f"- `{metrics_path.name}`: per-variant predictive metrics.",
            f"- `{recovery_path.name}`: per-variant latent/recovery diagnostics.",
            f"- `{within_kc_path.name}`: per-KC difficulty rank recovery and item counts.",
            f"- `{aggregate_path.name}`: across-variant means and standard deviations.",
            "",
        ]
    )
    report_path = run_dir / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s", report_path)
    return report_path


def _add_common_training_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--pebg-config", type=Path, default=DEFAULT_PEBG_CONFIG)
    parser.add_argument("--pebg-epochs", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--variant-workers",
        type=int,
        default=1,
        help=(
            "Number of spawned processes used for independent Synthetic-5 "
            "variants. Defaults to sequential execution."
        ),
    )
    parser.add_argument("--inner-val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    tune_parser = subparsers.add_parser("tune", help="Tune on variants 0--4.")
    _add_common_training_args(tune_parser)
    tune_parser.add_argument("--model", choices=["xkt", "e-xkt"], required=True)
    tune_parser.add_argument("--study-name", required=True)
    tune_parser.add_argument("--variants", default="0-4")
    tune_parser.add_argument("--n-trials", type=int, default=30)
    tune_parser.add_argument("--allow-evaluation-variants", action="store_true")

    eval_parser = subparsers.add_parser(
        "evaluate", help="Run the frozen mechanism suite on variants 5--19."
    )
    _add_common_training_args(eval_parser)
    eval_parser.add_argument("--tag", required=True)
    eval_parser.add_argument("--variants", default="5-19")
    eval_parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    eval_parser.add_argument("--xkt-best-config", type=Path, required=True)
    eval_parser.add_argument("--exkt-best-config", type=Path, required=True)
    eval_parser.add_argument(
        "--diagnostics", choices=["full", "none"], default="full"
    )
    eval_parser.add_argument("--allow-development-variants", action="store_true")
    eval_parser.add_argument(
        "--include",
        action="append",
        default=[],
        metavar="GLOB",
        help="Run only synthetic configuration IDs matching this glob; repeatable.",
    )
    eval_parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="GLOB",
        help="Skip synthetic configuration IDs matching this glob; repeatable.",
    )

    report_parser = subparsers.add_parser(
        "report", help="Aggregate predictive and recovery results."
    )
    report_parser.add_argument("--run-dir", type=Path, required=True)
    report_parser.add_argument(
        "--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    if hasattr(args, "inner_val_ratio") and not 0.0 < args.inner_val_ratio < 0.5:
        raise SystemExit("--inner-val-ratio must be between 0 and 0.5.")
    if hasattr(args, "variant_workers") and args.variant_workers < 1:
        raise SystemExit("--variant-workers must be >= 1.")
    if (
        getattr(args, "variant_workers", 1) > 1
        and getattr(args, "device", "cpu") in {"auto", "cuda"}
        and torch.cuda.is_available()
    ):
        logger.warning(
            "Running parallel Synthetic-5 variants on CUDA may over-subscribe "
            "GPU memory. Lower --variant-workers if this becomes unstable."
        )
    try:
        if args.command == "tune":
            output = tune(args)
        elif args.command == "evaluate":
            output = evaluate(args)
        else:
            output = report(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    print(output)


if __name__ == "__main__":
    main()
