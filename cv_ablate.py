"""
Final-evaluation ablation runner for XKT/e-XKT.

This script evaluates fixed model configurations on the held-out evaluation
pool from a CV split manifest. It mirrors the leakage-safe pieces of
cv_tune.py: explicit student folds, fold-specific PEBG embeddings, and
optional fold-level parallelism.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import logging
import math
import multiprocessing as mp
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from cv_tune import (
    D_A,
    D_C,
    D_K,
    EMBED_DIM,
    GRAD_CLIP,
    KMP_WINDOW,
    N_HEADS,
    STATE_DIM,
    _device_description,
    _fold_student_ids,
    _instantiate_model,
    _json_default,
    _load_family,
    _load_manifest,
    _load_pebg_config,
    _load_pebg_into_model,
    _pool_folds,
    _resolve_device,
    ensure_fold_pebg,
)
from dataset_support import (
    DATASET_CHOICES,
    checkpoint_metadata,
    normalise_dataset,
    resolve_artifact_dataset,
    resolve_dataset_paths,
)
from cv_splits import derive_component_seed


ROOT = Path(__file__).resolve().parent
DEFAULT_SPLIT_MANIFEST = Path("outputs") / "cv" / "splits" / "assist2009_seed42.json"
DEFAULT_OUTPUT_ROOT = Path("outputs") / "cv"
DEFAULT_PEBG_CONFIG = Path("configs") / "pebg.json"
PEBG_TRAIN_SCOPE = "outer_train_precomputed_v1"
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEED = 42
DEFAULT_INNER_VAL_RATIO = 0.10

logger = logging.getLogger("cv_ablate")


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return payload


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)


def _jsonable_metrics(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _parse_override_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _parse_set_args(values: list[str]) -> dict:
    overrides: dict[str, Any] = {}
    for item in values:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got: {item}")
        key, raw = item.split("=", 1)
        key = key.strip()
        if not key:
            raise SystemExit(f"--set expects a non-empty key, got: {item}")
        overrides[key] = _parse_override_value(raw)
    return overrides


def _normalise_model_config(model_name: str, cfg: dict) -> dict:
    out = dict(cfg)
    out.setdefault("lr", 1e-3)
    out.setdefault("weight_decay", 1e-5)
    out.setdefault("c_theta", 1.0)
    if model_name == "e-xkt":
        out.setdefault("lambda_rt", 0.5)
        out.setdefault("lambda_item_disc_mean", 0.0)
        out.setdefault("lambda_difficulty_mean", 0.0)
        out.setdefault("use_item_disc", True)
        out.setdefault("use_dina", True)
        out.setdefault("use_aux_time", True)
        out.setdefault("use_rt_in_amp", True)
        out.setdefault("use_engagement", True)
        out.setdefault("eng_hidden_dim", 64)
        out.setdefault("guess_ceiling", 0.15)
        out.setdefault("rpe_gradient_policy", "detached")
        out.setdefault("forgetting_mode", "global")
        out.setdefault("forgetting_gradient_policy", "detached")
        out.setdefault("tanh_difficulty", False)
        out.setdefault("kc_attention_mode", "hard")
        out.setdefault("kc_recency_mode", "expert")
        out.setdefault("lambda_kc_alignment", 0.0)
    else:
        out.setdefault("softmax_slp", False)
        out.setdefault("normalise_slp", False)
    return out


def _resolve_ablation_config(
    config_path: Path,
    set_overrides: dict,
    base_best_config_override: Path | None = None,
) -> dict:
    ablation = _load_json(config_path)
    missing = [k for k in ("id", "model", "base_best_config") if k not in ablation]
    if missing:
        raise ValueError(f"{config_path} is missing required keys: {missing}")

    model_name = ablation["model"]
    if model_name not in {"xkt", "e-xkt"}:
        raise ValueError(f"{config_path}: model must be 'xkt' or 'e-xkt'.")

    base_path = (
        Path(base_best_config_override)
        if base_best_config_override is not None
        else Path(ablation["base_best_config"])
    )
    base = _load_json(base_path)
    if base.get("model") != model_name:
        raise ValueError(
            f"{config_path}: base config model {base.get('model')!r} does not "
            f"match ablation model {model_name!r}."
        )

    model_cfg = dict(base.get("resolved_config", {}))
    model_cfg.update(ablation.get("overrides", {}))
    model_cfg.update(set_overrides)
    model_cfg = _normalise_model_config(model_name, model_cfg)
    if model_name == "e-xkt":
        lambda_difficulty_mean = float(model_cfg["lambda_difficulty_mean"])
        if lambda_difficulty_mean < 0.0:
            raise ValueError(f"{config_path}: lambda_difficulty_mean must be >= 0.")
        if lambda_difficulty_mean > 0.0 and not model_cfg["tanh_difficulty"]:
            raise ValueError(
                f"{config_path}: lambda_difficulty_mean requires tanh_difficulty=true "
                "because zero is outside sigmoid difficulty's usable range."
            )
        if model_cfg["kc_attention_mode"] not in {"hard", "soft"}:
            raise ValueError(
                f"{config_path}: kc_attention_mode must be 'hard' or 'soft'."
            )
        if model_cfg["kc_recency_mode"] not in {"expert", "inferred"}:
            raise ValueError(
                f"{config_path}: kc_recency_mode must be 'expert' or 'inferred'."
            )
        if (
            model_cfg["kc_recency_mode"] == "inferred"
            and model_cfg["kc_attention_mode"] != "soft"
        ):
            raise ValueError(
                f"{config_path}: inferred KC recency requires kc_attention_mode='soft'."
            )
        if float(model_cfg["lambda_kc_alignment"]) < 0.0:
            raise ValueError(f"{config_path}: lambda_kc_alignment must be >= 0.")
        guess_ceiling = float(model_cfg["guess_ceiling"])
        if not 0.0 < guess_ceiling <= 0.9:
            raise ValueError(
                f"{config_path}: guess_ceiling must be > 0 and <= 0.9."
            )
        if model_cfg["rpe_gradient_policy"] not in {"detached", "correctness"}:
            raise ValueError(
                f"{config_path}: rpe_gradient_policy must be 'detached' or "
                "'correctness'."
            )
        if model_cfg["forgetting_mode"] not in {"global", "rpe"}:
            raise ValueError(
                f"{config_path}: forgetting_mode must be 'global' or 'rpe'."
            )
        if model_cfg["forgetting_mode"] == "rpe" and not model_cfg["use_engagement"]:
            raise ValueError(
                f"{config_path}: forgetting_mode='rpe' requires use_engagement=true."
            )
        if model_cfg["forgetting_gradient_policy"] not in {
            "detached", "correctness"
        }:
            raise ValueError(
                f"{config_path}: forgetting_gradient_policy must be 'detached' "
                "or 'correctness'."
            )
        if (
            model_cfg["forgetting_mode"] != "rpe"
            and model_cfg["forgetting_gradient_policy"] != "detached"
        ):
            raise ValueError(
                f"{config_path}: forgetting_gradient_policy='correctness' "
                "requires forgetting_mode='rpe'."
            )

    return {
        "path": str(config_path),
        "raw": ablation,
        "base": base,
        "id": str(ablation["id"]),
        "tag": ablation.get("tag") or datetime.now().strftime("%Y-%m-%dT%H-%M-%S"),
        "model": model_name,
        "description": ablation.get("description", ""),
        "base_best_config": str(base_path),
        "model_config": model_cfg,
    }


def _split_inner_train_val(
    train_ids: list[int],
    val_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    if len(train_ids) < 2:
        raise ValueError("Need at least two training students for inner validation.")
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(int(sid) for sid in train_ids))
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_ratio)))
    n_val = min(n_val, len(ids) - 1)
    val_ids = sorted(int(sid) for sid in ids[:n_val])
    inner_train_ids = sorted(int(sid) for sid in ids[n_val:])
    return inner_train_ids, val_ids


def _fold_seed_bundle(args: argparse.Namespace, fold_id: int) -> dict[str, Any]:
    """Return explicit stage seeds, preserving the historical default policy."""
    repetition_seed = getattr(args, "repetition_seed", None)
    if repetition_seed is None:
        legacy_seed = int(args.seed) + int(fold_id)
        return {
            "policy": "legacy_coupled_v1",
            "repetition_seed": None,
            "inner_split_seed": legacy_seed,
            "pebg_seed": legacy_seed,
            "model_seed": legacy_seed,
        }
    return {
        "policy": "independent_components_v1",
        "repetition_seed": int(repetition_seed),
        "inner_split_seed": derive_component_seed(
            repetition_seed, "inner_split", fold_id
        ),
        "pebg_seed": derive_component_seed(repetition_seed, "pebg", fold_id),
        "model_seed": derive_component_seed(
            repetition_seed, "model_training", fold_id
        ),
    }


def _kc_alignment_term(
    diagnostics: dict[str, torch.Tensor],
    interaction_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean tag-set loss and the padding/zero-tag filtered mask."""
    if "expert_tag_count" not in diagnostics:
        return interaction_mask.new_zeros((), dtype=torch.float32), torch.zeros_like(
            interaction_mask
        )
    kc_valid_mask = interaction_mask & (diagnostics["expert_tag_count"] > 0)
    if kc_valid_mask.any():
        return diagnostics["kc_alignment_loss"][kc_valid_mask].mean(), kc_valid_mask
    # Preserve device/dtype and a valid zero-gradient graph when a batch has no tags.
    return diagnostics["kc_alignment_loss"].sum() * 0.0, kc_valid_mask


@torch.no_grad()
def _evaluate(model: nn.Module, loader, device: torch.device, model_name: str) -> dict:
    model.eval()
    all_probs: list[float] = []
    all_targets: list[float] = []
    per_student_aucs: list[float] = []
    total_loss = 0.0
    total_steps = 0
    brier_sum = 0.0
    rt_mse_sum = 0.0
    rt_mse_steps = 0
    item_disc_sum = 0.0
    item_disc_steps = 0
    difficulty_sum = 0.0
    difficulty_steps = 0
    kc_tag_mass_sum = 0.0
    kc_off_tag_mass_sum = 0.0
    kc_alignment_loss_sum = 0.0
    kc_alignment_steps = 0
    zero_tag_steps = 0
    kc_tag_mass_values: list[np.ndarray] = []
    kc_off_tag_mass_values: list[np.ndarray] = []
    kc_alignment_values: list[np.ndarray] = []
    expert_tag_count_values: list[np.ndarray] = []

    for batch in loader:
        q_ids = batch["q_ids"].to(device)
        responses = batch["responses"].to(device)
        concepts = batch["concept_dists"].to(device)
        co_idx = batch["co_indices"].to(device)
        t_intvl = batch["time_intervals"].to(device)
        attrs = batch["attrs"].to(device)
        targets = batch["targets"].to(device)

        if model_name == "e-xkt":
            rt_seq = batch["rt_seq"].to(device)
            probs, rt_preds, diagnostics = model(
                q_ids,
                responses,
                concepts,
                co_idx,
                t_intvl,
                attrs,
                rt_seq=rt_seq,
                return_diagnostics=True,
            )
        else:
            rt_seq = None
            rt_preds = None
            diagnostics = {}
            probs = model(q_ids, responses, concepts, co_idx, t_intvl, attrs)

        p = probs.clamp(1e-4, 1.0 - 1e-4)
        mask = targets >= 0.0
        if mask.sum() == 0:
            continue

        t = targets[mask]
        pm = p[mask]
        loss = -(t * torch.log(pm) + (1.0 - t) * torch.log(1.0 - pm))
        total_loss += loss.sum().item()
        total_steps += int(mask.sum().item())
        brier_sum += (pm - t).pow(2).sum().item()

        all_probs.extend(pm.cpu().tolist())
        all_targets.extend(t.cpu().tolist())

        if model_name == "e-xkt":
            if rt_preds is not None and rt_seq is not None:
                rt_mask = mask & (rt_seq.abs() > 1e-6)
                if rt_mask.sum() > 0:
                    rt_mse_sum += (rt_preds[rt_mask] - rt_seq[rt_mask]).pow(2).sum().item()
                    rt_mse_steps += int(rt_mask.sum().item())
            if "item_disc" in diagnostics:
                item_disc = diagnostics["item_disc"][mask]
                item_disc_sum += item_disc.sum().item()
                item_disc_steps += int(item_disc.numel())
            if "difficulty" in diagnostics:
                difficulty = diagnostics["difficulty"][mask]
                difficulty_sum += difficulty.sum().item()
                difficulty_steps += int(difficulty.numel())
            if "expert_tag_count" in diagnostics:
                expert_tag_count = diagnostics["expert_tag_count"]
                kc_valid_mask = mask & (expert_tag_count > 0)
                zero_tag_steps += int((mask & (expert_tag_count <= 0)).sum().item())
                expert_tag_count_values.append(expert_tag_count[mask].cpu().numpy())
                if kc_valid_mask.any():
                    tag_mass = diagnostics["kc_tag_mass"][kc_valid_mask]
                    off_tag_mass = diagnostics["kc_off_tag_mass"][kc_valid_mask]
                    alignment_loss = diagnostics["kc_alignment_loss"][kc_valid_mask]
                    kc_tag_mass_values.append(tag_mass.cpu().numpy())
                    kc_off_tag_mass_values.append(off_tag_mass.cpu().numpy())
                    kc_alignment_values.append(alignment_loss.cpu().numpy())
                    kc_tag_mass_sum += tag_mass.sum().item()
                    kc_off_tag_mass_sum += off_tag_mass.sum().item()
                    kc_alignment_loss_sum += alignment_loss.sum().item()
                    kc_alignment_steps += int(tag_mass.numel())

        for b in range(p.shape[0]):
            s_mask = mask[b]
            if s_mask.sum() < 2:
                continue
            s_tgt = targets[b][s_mask].cpu().tolist()
            s_prob = p[b][s_mask].cpu().tolist()
            if len(set(s_tgt)) > 1:
                per_student_aucs.append(roc_auc_score(s_tgt, s_prob))

    global_auc = roc_auc_score(all_targets, all_probs) if len(set(all_targets)) > 1 else float("nan")
    model.train()
    def distribution(values: list[np.ndarray]) -> dict | None:
        if not values:
            return None
        arr = np.concatenate([value.reshape(-1) for value in values])
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
        }

    kc_diagnostics = {
        "kc_tag_mass": distribution(kc_tag_mass_values),
        "kc_off_tag_mass": distribution(kc_off_tag_mass_values),
        "kc_alignment_loss": distribution(kc_alignment_values),
        "expert_tag_count": distribution(expert_tag_count_values),
        "zero_tag_rate": zero_tag_steps / max(total_steps, 1),
    }
    if kc_off_tag_mass_values:
        off_tag = np.concatenate(
            [value.reshape(-1) for value in kc_off_tag_mass_values]
        )
        kc_diagnostics["kc_off_tag_mass_proportions"] = {
            "gt_0_01": float(np.mean(off_tag > 0.01)),
            "gt_0_05": float(np.mean(off_tag > 0.05)),
            "gt_0_10": float(np.mean(off_tag > 0.10)),
            "gt_0_20": float(np.mean(off_tag > 0.20)),
        }

    return {
        "loss": total_loss / max(total_steps, 1),
        "auc_global": float(global_auc),
        "auc_macro": float(np.mean(per_student_aucs)) if per_student_aucs else float("nan"),
        "brier": brier_sum / max(total_steps, 1),
        "rt_mse": rt_mse_sum / rt_mse_steps if rt_mse_steps > 0 else None,
        "item_disc_mean": item_disc_sum / item_disc_steps if item_disc_steps > 0 else None,
        "difficulty_mean": difficulty_sum / difficulty_steps if difficulty_steps > 0 else None,
        "kc_tag_mass_mean": kc_tag_mass_sum / kc_alignment_steps if kc_alignment_steps > 0 else None,
        "kc_off_tag_mass_mean": kc_off_tag_mass_sum / kc_alignment_steps if kc_alignment_steps > 0 else None,
        "kc_alignment_loss": kc_alignment_loss_sum / kc_alignment_steps if kc_alignment_steps > 0 else None,
        "zero_tag_rate": zero_tag_steps / max(total_steps, 1),
        "kc_diagnostics": kc_diagnostics,
        "n_steps": total_steps,
        "n_macro_students": len(per_student_aucs),
    }


def _diagnostic_summary(records: list[dict], model_name: str) -> dict:
    def concat(name: str) -> np.ndarray:
        vals = [np.asarray(rec[name]).reshape(-1) for rec in records if name in rec]
        return np.concatenate(vals) if vals else np.asarray([], dtype=float)

    def stats(name: str) -> dict | None:
        arr = concat(name)
        if arr.size == 0:
            return None
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
        }

    def tagged_stats(name: str) -> dict | None:
        values: list[np.ndarray] = []
        for rec in records:
            if name not in rec or "expert_tag_count" not in rec:
                continue
            arr = np.asarray(rec[name]).reshape(-1)
            valid = np.asarray(rec["expert_tag_count"]).reshape(-1) > 0
            values.append(arr[valid])
        if not values or not any(value.size for value in values):
            return None
        arr = np.concatenate([value for value in values if value.size])
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
        }

    summary = {
        "model": model_name,
        "n_students": len(records),
        "n_steps": int(sum(int(rec.get("seq_len", 0)) for rec in records)),
        "pred_response": stats("pred_response"),
        "actual_response": stats("actual_response"),
        "ability": stats("ability"),
        "difficulty": stats("difficulty"),
        "mastery": stats("mastery"),
        "mastery_raw": stats("mastery_raw"),
        "alpha": stats("alpha"),
    }
    if model_name == "e-xkt":
        summary.update(
            {
                "item_disc": stats("item_disc"),
                "sigma_mirt": stats("sigma_mirt"),
                "g_guess": stats("g_guess"),
                "g_slip": stats("g_slip"),
                "g_intern": stats("g_intern"),
                "g_forget": stats("g_forget"),
                "forget_coefficient": stats("forget_coefficient"),
                "internalise_update_norm": stats("internalise_update_norm"),
                "forget_update_norm": stats("forget_update_norm"),
                "forget_update_ratio": stats("forget_update_ratio"),
                "memory_norm_pre_update": stats("memory_norm_pre_update"),
                "pred_rt": stats("pred_rt"),
                "actual_rt": stats("actual_rt"),
                "p_guess_correct": stats("p_guess_correct"),
                "p_knew_correct": stats("p_knew_correct"),
                "p_slip_incorrect": stats("p_slip_incorrect"),
                "kc_tag_mass": tagged_stats("kc_tag_mass"),
                "kc_off_tag_mass": tagged_stats("kc_off_tag_mass"),
                "kc_alignment_loss": tagged_stats("kc_alignment_loss"),
                "expert_tag_count": stats("expert_tag_count"),
            }
        )
        off_tag_values = []
        for rec in records:
            if "kc_off_tag_mass" not in rec or "expert_tag_count" not in rec:
                continue
            valid = np.asarray(rec["expert_tag_count"]).reshape(-1) > 0
            off_tag_values.append(np.asarray(rec["kc_off_tag_mass"]).reshape(-1)[valid])
        off_tag = (
            np.concatenate([value for value in off_tag_values if value.size])
            if any(value.size for value in off_tag_values)
            else np.asarray([], dtype=float)
        )
        if off_tag.size:
            summary["kc_off_tag_mass_proportions"] = {
                "gt_0_01": float(np.mean(off_tag > 0.01)),
                "gt_0_05": float(np.mean(off_tag > 0.05)),
                "gt_0_10": float(np.mean(off_tag > 0.10)),
                "gt_0_20": float(np.mean(off_tag > 0.20)),
            }
        expert_tag_count = concat("expert_tag_count")
        summary["zero_tag_rate"] = (
            float(np.mean(expert_tag_count <= 0)) if expert_tag_count.size else None
        )
    return summary


@torch.no_grad()
def _save_diagnostics(
    model: nn.Module,
    loader,
    device: torch.device,
    model_name: str,
    fold_dir: Path,
    meta: dict,
    dataset: str = "assist2009",
) -> dict:
    from inspect_model import _exkt_explain_forward, _xkt_explain_forward

    explain_fn = _exkt_explain_forward if model_name == "e-xkt" else _xkt_explain_forward
    model.eval()
    records: list[dict] = []
    student_idx = 0
    for batch in loader:
        recs = explain_fn(model, batch, device)
        batch_student_ids = batch.get("student_ids")
        for batch_index, rec in enumerate(recs):
            rec["student_idx"] = student_idx
            if batch_student_ids is not None:
                rec["student_id"] = int(batch_student_ids[batch_index].item())
            student_idx += 1
            records.append(rec)

    payload = {
        "dataset": dataset,
        "model": model_name,
        "num_kcs": meta["num_kcs"],
        "student_id_join": "explicit" if records and "student_id" in records[0] else "legacy_index",
        "records": records,
    }
    with (fold_dir / "diagnostics.pkl").open("wb") as fh:
        pickle.dump(payload, fh)

    summary = _diagnostic_summary(records, model_name)
    if model_name == "e-xkt":
        summary["kc_attention_mode"] = getattr(model, "kc_attention_mode", "hard")
        summary["kc_recency_mode"] = getattr(model, "kc_recency_mode", "expert")
        summary["forgetting_mode"] = getattr(model, "forgetting_mode", "global")
        summary["rpe_gradient_policy"] = getattr(
            model, "rpe_gradient_policy", "detached"
        )
        summary["forgetting_gradient_policy"] = getattr(
            model, "forgetting_gradient_policy", "detached"
        )
    _save_json(fold_dir / "diagnostics_summary.json", summary)
    model.train()
    return summary


def _train_one_fold(
    model_name: str,
    XKT,
    get_dataloaders,
    processed_dir: Path,
    outer_train_ids: list[int],
    test_ids: list[int],
    pebg_path: Path,
    fold_dir: Path,
    cfg: dict,
    epochs: int,
    batch_size: int,
    min_seq_len: int,
    max_seq_len: int,
    seed: int,
    inner_val_ratio: float,
    device: torch.device,
    save_diagnostics: bool,
    dataset: str = "assist2009",
    inner_train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    inner_seed: int | None = None,
    seed_metadata: dict[str, Any] | None = None,
) -> dict:
    if pebg_path.resolve() == (processed_dir / "pebg_embeddings.pt").resolve():
        raise RuntimeError("Ablation evaluation must not use processed/pebg_embeddings.pt.")

    torch.manual_seed(seed)
    np.random.seed(seed)
    fold_dir.mkdir(parents=True, exist_ok=True)

    if (inner_train_ids is None) != (val_ids is None):
        raise ValueError(
            "inner_train_ids and val_ids must be supplied together."
        )
    if inner_train_ids is None:
        effective_inner_seed = seed if inner_seed is None else int(inner_seed)
        train_ids, val_ids = _split_inner_train_val(
            outer_train_ids, inner_val_ratio, effective_inner_seed
        )
    else:
        train_ids = sorted({int(student_id) for student_id in inner_train_ids})
        val_ids = sorted({int(student_id) for student_id in val_ids})
        outer_set = {int(student_id) for student_id in outer_train_ids}
        if not train_ids or not val_ids:
            raise ValueError("Explicit inner training and validation sets cannot be empty.")
        if set(train_ids) & set(val_ids):
            raise ValueError("Explicit inner training and validation sets overlap.")
        if (set(train_ids) | set(val_ids)) - outer_set:
            raise ValueError(
                "Explicit inner training/validation students must belong to "
                "outer_train_ids."
            )
    train_loader, val_loader, test_loader, meta = get_dataloaders(
        processed_dir=processed_dir,
        pebg_path=pebg_path,
        dataset=dataset,
        max_seq_len=max_seq_len,
        min_seq_len=min_seq_len,
        batch_size=batch_size,
        seed=seed,
        train_student_ids=train_ids,
        val_student_ids=val_ids,
        test_student_ids=test_ids,
    )

    model = _instantiate_model(model_name, XKT, meta, cfg).to(device)
    if meta["pebg_emb"] is not None:
        _load_pebg_into_model(model, meta["pebg_emb"], EMBED_DIM, device, freeze=True)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )

    history: list[dict] = []
    best_epoch = 0
    best_auc = -1.0
    best_val_metrics: dict[str, Any] = {}
    checkpoint = fold_dir / "checkpoint.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_steps = 0
        train_kc_alignment_sum = 0.0
        train_kc_off_tag_sum = 0.0
        train_kc_steps = 0
        train_zero_tag_steps = 0
        train_kc_tag_values: list[np.ndarray] = []
        train_kc_off_tag_values: list[np.ndarray] = []
        train_kc_alignment_values: list[np.ndarray] = []
        train_expert_tag_count_values: list[np.ndarray] = []

        for batch in train_loader:
            q_ids = batch["q_ids"].to(device)
            responses = batch["responses"].to(device)
            concepts = batch["concept_dists"].to(device)
            co_idx = batch["co_indices"].to(device)
            t_intvl = batch["time_intervals"].to(device)
            attrs = batch["attrs"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            if model_name == "e-xkt":
                rt_seq = batch["rt_seq"].to(device)
                need_regularisation_diag = (
                    cfg["lambda_item_disc_mean"] > 0.0
                    or cfg["lambda_difficulty_mean"] > 0.0
                    or cfg["kc_attention_mode"] == "soft"
                )
                if need_regularisation_diag:
                    probs, rt_preds, diagnostics = model(
                        q_ids,
                        responses,
                        concepts,
                        co_idx,
                        t_intvl,
                        attrs,
                        rt_seq=rt_seq,
                        return_diagnostics=True,
                    )
                else:
                    probs, rt_preds = model(
                        q_ids,
                        responses,
                        concepts,
                        co_idx,
                        t_intvl,
                        attrs,
                        rt_seq=rt_seq,
                    )
                    diagnostics = {}
            else:
                rt_seq = None
                rt_preds = None
                diagnostics = {}
                probs = model(q_ids, responses, concepts, co_idx, t_intvl, attrs)

            p = probs.clamp(1e-4, 1.0 - 1e-4)
            mask = targets >= 0.0
            t = targets[mask]
            pm = p[mask]
            loss_correct = -(t * torch.log(pm) + (1.0 - t) * torch.log(1.0 - pm))
            loss = loss_correct.mean()

            if model_name == "e-xkt":
                if cfg["use_aux_time"]:
                    rt_mask = mask & (rt_seq.abs() > 1e-6)
                    if rt_mask.sum() > 0:
                        loss_time = (rt_preds[rt_mask] - rt_seq[rt_mask]).pow(2).mean()
                    else:
                        loss_time = loss.new_tensor(0.0)
                else:
                    loss_time = loss.new_tensor(0.0)

                if cfg["lambda_item_disc_mean"] > 0.0 and "item_disc" in diagnostics:
                    loss_item_disc = (diagnostics["item_disc"][mask].mean() - 1.0).pow(2)
                else:
                    loss_item_disc = loss.new_tensor(0.0)

                if cfg["lambda_difficulty_mean"] > 0.0 and "difficulty" in diagnostics:
                    loss_difficulty_mean = diagnostics["difficulty"][mask].mean().pow(2)
                else:
                    loss_difficulty_mean = loss.new_tensor(0.0)

                if "expert_tag_count" in diagnostics:
                    expert_tag_count = diagnostics["expert_tag_count"]
                    loss_kc_alignment, kc_valid_mask = _kc_alignment_term(
                        diagnostics,
                        mask,
                    )
                    train_zero_tag_steps += int(
                        (mask & (expert_tag_count <= 0)).sum().item()
                    )
                    train_expert_tag_count_values.append(
                        expert_tag_count[mask].detach().cpu().numpy()
                    )
                    if kc_valid_mask.any():
                        train_kc_alignment_sum += diagnostics["kc_alignment_loss"][
                            kc_valid_mask
                        ].sum().item()
                        train_kc_off_tag_sum += diagnostics["kc_off_tag_mass"][
                            kc_valid_mask
                        ].sum().item()
                        train_kc_steps += int(kc_valid_mask.sum().item())
                        train_kc_tag_values.append(
                            diagnostics["kc_tag_mass"][kc_valid_mask]
                            .detach()
                            .cpu()
                            .numpy()
                        )
                        train_kc_off_tag_values.append(
                            diagnostics["kc_off_tag_mass"][kc_valid_mask]
                            .detach()
                            .cpu()
                            .numpy()
                        )
                        train_kc_alignment_values.append(
                            diagnostics["kc_alignment_loss"][kc_valid_mask]
                            .detach()
                            .cpu()
                            .numpy()
                        )
                else:
                    loss_kc_alignment = loss.new_tensor(0.0)

                loss = (
                    loss
                    + cfg["lambda_rt"] * loss_time
                    + cfg["lambda_item_disc_mean"] * loss_item_disc
                    + cfg["lambda_difficulty_mean"] * loss_difficulty_mean
                    + cfg["lambda_kc_alignment"] * loss_kc_alignment
                )

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            train_loss_sum += loss_correct.sum().item()
            train_steps += int(mask.sum().item())

        val_metrics = _evaluate(model, val_loader, device, model_name)
        train_loss = train_loss_sum / max(train_steps, 1)
        train_kc_alignment = (
            train_kc_alignment_sum / train_kc_steps
            if train_kc_steps > 0
            else None
        )
        train_kc_off_tag_mass = (
            train_kc_off_tag_sum / train_kc_steps
            if train_kc_steps > 0
            else None
        )

        def train_distribution(values: list[np.ndarray]) -> dict | None:
            if not values:
                return None
            arr = np.concatenate([value.reshape(-1) for value in values])
            return {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "median": float(np.median(arr)),
                "p95": float(np.percentile(arr, 95)),
                "max": float(np.max(arr)),
            }

        train_kc_diagnostics = {
            "kc_tag_mass": train_distribution(train_kc_tag_values),
            "kc_off_tag_mass": train_distribution(train_kc_off_tag_values),
            "kc_alignment_loss": train_distribution(train_kc_alignment_values),
            "expert_tag_count": train_distribution(train_expert_tag_count_values),
            "zero_tag_rate": train_zero_tag_steps / max(train_steps, 1),
        }
        if train_kc_off_tag_values:
            train_off_tag = np.concatenate(
                [value.reshape(-1) for value in train_kc_off_tag_values]
            )
            train_kc_diagnostics["kc_off_tag_mass_proportions"] = {
                "gt_0_01": float(np.mean(train_off_tag > 0.01)),
                "gt_0_05": float(np.mean(train_off_tag > 0.05)),
                "gt_0_10": float(np.mean(train_off_tag > 0.10)),
                "gt_0_20": float(np.mean(train_off_tag > 0.20)),
            }
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_kc_alignment_loss": train_kc_alignment,
                "train_kc_off_tag_mass": train_kc_off_tag_mass,
                "train_zero_tag_rate": train_zero_tag_steps / max(train_steps, 1),
                "train_kc_diagnostics": train_kc_diagnostics,
                **{f"val_{key}": value for key, value in val_metrics.items()},
            }
        )

        if val_metrics["auc_global"] > best_auc:
            best_auc = val_metrics["auc_global"]
            best_epoch = epoch
            best_val_metrics = val_metrics
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "dataset": dataset,
                    "config": cfg,
                    "seed_metadata": seed_metadata,
                    "meta": checkpoint_metadata(
                        dataset,
                        num_questions=meta["num_questions"],
                        num_kcs=meta["num_kcs"],
                        num_combos=meta["num_combos"],
                        attr_dim=meta["attr_dim"],
                        question_types=meta["question_types"],
                        time_interval_encoding=meta["time_interval_encoding"],
                    ),
                },
                checkpoint,
            )

    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_metrics = _evaluate(model, test_loader, device, model_name)
    diag_summary = _save_diagnostics(
        model, test_loader, device, model_name, fold_dir, meta, dataset
    ) if save_diagnostics else None

    metrics = {
        "dataset": dataset,
        "best_epoch": best_epoch,
        "best_val_auc_global": best_auc,
        "best_val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "n_outer_train_students": len(outer_train_ids),
        "n_inner_train_students": meta["n_train"],
        "n_inner_val_students": meta["n_val"],
        "n_test_students": meta["n_test"],
        "pebg_train_scope": PEBG_TRAIN_SCOPE,
        "n_pebg_train_students": len(outer_train_ids),
        "pebg_path": str(pebg_path),
        "checkpoint": str(checkpoint),
        "diagnostics": str(fold_dir / "diagnostics.pkl") if save_diagnostics else None,
        "seed_metadata": seed_metadata,
    }
    _save_json(fold_dir / "training_history.json", history)
    _save_json(fold_dir / "fold_metrics.json", metrics)
    _save_json(fold_dir / "fold_config.json", cfg)
    _save_json(
        fold_dir / "student_split.json",
        {
            "outer_train_ids": outer_train_ids,
            "inner_train_ids": train_ids,
            "inner_val_ids": val_ids,
            "test_ids": test_ids,
            "seed_metadata": seed_metadata,
        },
    )
    _save_json(
        fold_dir / "fold_context.json",
        {
            "dataset": dataset,
            "model": model_name,
            "config": cfg,
            "pebg_train_scope": PEBG_TRAIN_SCOPE,
            "pebg_train_ids": sorted(outer_train_ids),
            "outer_train_ids": outer_train_ids,
            "inner_train_ids": train_ids,
            "inner_val_ids": val_ids,
            "test_ids": test_ids,
            "seed_metadata": seed_metadata,
        },
    )
    if diag_summary is not None:
        metrics["diagnostics_summary"] = diag_summary
        _save_json(fold_dir / "fold_metrics.json", metrics)

    return metrics


def _fold_complete(fold_dir: Path, diagnostics: bool) -> bool:
    required = [
        fold_dir / "checkpoint.pt",
        fold_dir / "training_history.json",
        fold_dir / "fold_metrics.json",
        fold_dir / "fold_config.json",
        fold_dir / "student_split.json",
    ]
    if diagnostics:
        required.extend([fold_dir / "diagnostics.pkl", fold_dir / "diagnostics_summary.json"])
    return all(path.exists() for path in required)


def _fold_reusable(fold_dir: Path, job: dict) -> bool:
    """Require artifacts to match the requested config, split, and known seeds."""
    if not _fold_complete(fold_dir, job["save_diagnostics"]):
        return False
    saved_cfg = _normalise_model_config(
        job["model_name"], _load_json(fold_dir / "fold_config.json")
    )
    if saved_cfg != _normalise_model_config(job["model_name"], job["cfg"]):
        return False

    split = _load_json(fold_dir / "student_split.json")
    expected_inner, expected_val = _split_inner_train_val(
        job["outer_train_ids"],
        job["inner_val_ratio"],
        job["inner_seed"],
    )
    expected_split = {
        "outer_train_ids": sorted(job["outer_train_ids"]),
        "inner_train_ids": expected_inner,
        "inner_val_ids": expected_val,
        "test_ids": sorted(job["test_ids"]),
    }
    for key, expected in expected_split.items():
        if sorted(int(value) for value in split.get(key, [])) != expected:
            return False

    context_path = fold_dir / "fold_context.json"
    if not context_path.exists():
        return False
    context = _load_json(context_path)
    if context.get("seed_metadata") != job["seed_metadata"]:
        return False
    if context.get("dataset") != job["dataset"]:
        return False
    if context.get("model") != job["model_name"]:
        return False
    if context.get("pebg_train_scope") != PEBG_TRAIN_SCOPE:
        return False
    if sorted(int(value) for value in context.get("pebg_train_ids", [])) != sorted(job["outer_train_ids"]):
        return False
    return True


def _prepare_fold_pebg(job: dict, device: torch.device) -> Path:
    """Pre-compute the fold embedding from outer-training students only."""
    return ensure_fold_pebg(
        processed_dir=job["processed_dir"],
        study_dir=job["pebg_cache_dir"],
        model_name=job["model_name"],
        pool=job["pool"],
        fold_id=job["fold_id"],
        train_ids=job["outer_train_ids"],
        pebg_config=job["pebg_config"],
        device=device,
        seed=job["pebg_seed"],
        dataset=job["dataset"],
    )


def _execute_fold_job(job: dict, XKT, get_dataloaders, device: torch.device) -> dict:
    """Train one already-split fold using its pre-computed embedding."""
    metrics = _train_one_fold(
        model_name=job["model_name"],
        XKT=XKT,
        get_dataloaders=get_dataloaders,
        processed_dir=job["processed_dir"],
        outer_train_ids=job["outer_train_ids"],
        test_ids=job["test_ids"],
        pebg_path=job["pebg_path"],
        fold_dir=job["fold_dir"],
        cfg=job["cfg"],
        epochs=job["epochs"],
        batch_size=job["batch_size"],
        min_seq_len=job["min_seq_len"],
        max_seq_len=job["max_seq_len"],
        seed=job["train_seed"],
        inner_seed=job["inner_seed"],
        seed_metadata=job["seed_metadata"],
        inner_val_ratio=job["inner_val_ratio"],
        device=device,
        save_diagnostics=job["save_diagnostics"],
        dataset=job["dataset"],
        inner_train_ids=job["inner_train_ids"],
        val_ids=job["inner_val_ids"],
    )
    return metrics


def _run_fold_job(job: dict) -> dict:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    if _fold_reusable(job["fold_dir"], job):
        logger.info("Fold %d already complete; reusing artifacts.", job["fold_id"])
        return {"fold_id": job["fold_id"], "skipped": True, **_jsonable_metrics(job["fold_dir"] / "fold_metrics.json")}
    if _fold_complete(job["fold_dir"], job["save_diagnostics"]):
        raise ValueError(
            f"Completed fold {job['fold_dir']} does not match the requested "
            "config, split, or seed policy. Use a new --tag."
        )

    XKT, get_dataloaders = _load_family(job["model_name"])
    device = _resolve_device(job["device"])
    logger.info("Fold worker %d using device %s", job["fold_id"], _device_description(device))
    metrics = _execute_fold_job(job, XKT, get_dataloaders, device)
    return {"fold_id": job["fold_id"], "skipped": False, **metrics}


def _mean_std(values: list[Any]) -> dict | None:
    nums = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not nums:
        return None
    return {
        "mean": float(np.mean(nums)),
        "std": float(np.std(nums)),
        "values": nums,
    }


def _summarise_folds(fold_metrics: list[dict]) -> dict:
    tests = [row["test_metrics"] for row in fold_metrics]
    return {
        "n_folds": len(fold_metrics),
        "fold_ids": [int(row["fold_id"]) for row in fold_metrics],
        "auc_global": _mean_std([m["auc_global"] for m in tests]),
        "auc_macro": _mean_std([m["auc_macro"] for m in tests]),
        "loss": _mean_std([m["loss"] for m in tests]),
        "brier": _mean_std([m["brier"] for m in tests]),
        "rt_mse": _mean_std([m["rt_mse"] for m in tests]),
        "item_disc_mean": _mean_std([m["item_disc_mean"] for m in tests]),
        "difficulty_mean": _mean_std([m.get("difficulty_mean") for m in tests]),
        "kc_tag_mass_mean": _mean_std([m.get("kc_tag_mass_mean") for m in tests]),
        "kc_off_tag_mass_mean": _mean_std([m.get("kc_off_tag_mass_mean") for m in tests]),
        "kc_alignment_loss": _mean_std([m.get("kc_alignment_loss") for m in tests]),
        "zero_tag_rate": _mean_std([m.get("zero_tag_rate") for m in tests]),
        "n_steps": int(sum(int(m["n_steps"]) for m in tests)),
        "n_macro_students": int(sum(int(m["n_macro_students"]) for m in tests)),
        "folds": fold_metrics,
    }


def _add_file_logger(run_dir: Path) -> logging.Handler | None:
    if os.environ.get("CV_ABLATE_FILE_LOG", "1") == "0":
        return None
    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s  %(levelname)-8s  %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    logging.getLogger().addHandler(handler)
    return handler


def _remove_file_logger(handler: logging.Handler | None) -> None:
    if handler is not None:
        logging.getLogger().removeHandler(handler)
        handler.close()


def run_ablation(config_path: Path, args: argparse.Namespace) -> dict:
    set_overrides = _parse_set_args(args.set)
    ablation_preview = _load_json(config_path)
    model_name = ablation_preview.get("model")
    if model_name == "xkt":
        base_override = getattr(args, "xkt_best_config", None)
    elif model_name == "e-xkt":
        base_override = getattr(args, "exkt_best_config", None)
    else:
        base_override = None
    resolved = _resolve_ablation_config(
        config_path,
        set_overrides,
        base_best_config_override=base_override,
    )
    resolve_artifact_dataset(
        resolved["base"],
        args.dataset,
        artifact_name=resolved["base_best_config"],
    )
    manifest = _load_manifest(args.split_manifest)
    pebg_cfg = _load_pebg_config(args.pebg_config, pebg_epochs=args.pebg_epochs)
    folds = _pool_folds(manifest, args.pool, args.max_folds)
    if not folds:
        raise ValueError(f"No folds found for pool {args.pool!r}.")

    batch_dir = getattr(args, "batch_dir", None)
    if batch_dir is None:
        run_tag = args.tag or resolved["tag"]
        run_dir = args.output_root / "ablations" / run_tag
    else:
        run_tag = resolved["tag"]
        run_dir = Path(batch_dir) / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    file_handler = _add_file_logger(run_dir)

    try:
        logger.info("Ablation %s -> %s", resolved["id"], run_dir)
        logger.info("Model=%s folds=%s device=%s", resolved["model"], folds, args.device)

        metadata_path = run_dir / "run_metadata.json"
        if metadata_path.exists():
            existing_metadata = _load_json(metadata_path)
            stable_expected = {
                "dataset": args.dataset,
                "ablation_id": resolved["id"],
                "model": resolved["model"],
                "pool": args.pool,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "repetition_seed": args.repetition_seed,
                "inner_val_ratio": args.inner_val_ratio,
                "pebg_train_scope": PEBG_TRAIN_SCOPE,
                "diagnostics": args.diagnostics,
                "pebg_effective_config": pebg_cfg,
                "pebg_epochs_override": args.pebg_epochs,
                "min_seq_len_override": args.min_seq_len,
                "max_seq_len_override": args.max_seq_len,
            }
            mismatches = [
                key
                for key, expected in stable_expected.items()
                if existing_metadata.get(key) != expected
                and not (key == "repetition_seed" and expected is None and key not in existing_metadata)
            ]
            saved_cfg_path = run_dir / "resolved_model_config.json"
            if saved_cfg_path.exists() and _normalise_model_config(
                resolved["model"], _load_json(saved_cfg_path)
            ) != _normalise_model_config(resolved["model"], resolved["model_config"]):
                mismatches.append("resolved_model_config")
            saved_manifest_path = run_dir / "split_manifest_snapshot.json"
            if saved_manifest_path.exists() and _load_json(saved_manifest_path) != manifest:
                mismatches.append("split_manifest")
            if mismatches:
                raise ValueError(
                    f"Run directory {run_dir} contains incompatible artifacts "
                    f"({', '.join(sorted(set(mismatches)))}). Use a new --tag."
                )

        _save_json(run_dir / "ablation_config_snapshot.json", resolved["raw"])
        _save_json(run_dir / "resolved_model_config.json", resolved["model_config"])
        _save_json(run_dir / "split_manifest_snapshot.json", manifest)
        _save_json(run_dir / "pebg_config_snapshot.json", pebg_cfg)
        _save_json(
            metadata_path,
            {
                "tag": run_tag,
                "dataset": args.dataset,
                "ablation_id": resolved["id"],
                "description": resolved["description"],
                "model": resolved["model"],
                "config_path": str(config_path),
                "base_best_config": resolved["base_best_config"],
                "split_manifest": str(args.split_manifest),
                "processed_dir": str(args.processed_dir),
                "output_root": str(args.output_root),
                "run_dir": str(run_dir),
                "batch_dir": str(batch_dir) if batch_dir is not None else None,
                "pool": args.pool,
                "folds": folds,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "repetition_seed": args.repetition_seed,
                "seed_policy": (
                    "independent_components_v1"
                    if args.repetition_seed is not None
                    else "legacy_coupled_v1"
                ),
                "component_seeds": {
                    str(fold_id): _fold_seed_bundle(args, fold_id)
                    for fold_id in folds
                },
                "device": args.device,
                "fold_workers": args.fold_workers,
                "inner_val_ratio": args.inner_val_ratio,
                "pebg_train_scope": PEBG_TRAIN_SCOPE,
                "pebg_config": str(args.pebg_config),
                "pebg_effective_config": pebg_cfg,
                "pebg_epochs_override": args.pebg_epochs,
                "min_seq_len_override": args.min_seq_len,
                "max_seq_len_override": args.max_seq_len,
                "diagnostics": args.diagnostics,
                "set_overrides": set_overrides,
            },
        )

        jobs = []
        for fold_id in folds:
            outer_train_ids, test_ids = _fold_student_ids(manifest, args.pool, fold_id)
            seed_bundle = _fold_seed_bundle(args, fold_id)
            inner_train_ids, inner_val_ids = _split_inner_train_val(
                outer_train_ids,
                args.inner_val_ratio,
                seed_bundle["inner_split_seed"],
            )
            jobs.append(
                {
                    "model_name": resolved["model"],
                    "dataset": args.dataset,
                    "processed_dir": args.processed_dir,
                    "run_dir": run_dir,
                    "pebg_cache_dir": Path(batch_dir) if batch_dir is not None else run_dir,
                    "pool": args.pool,
                    "fold_id": fold_id,
                    "outer_train_ids": outer_train_ids,
                    "inner_train_ids": inner_train_ids,
                    "inner_val_ids": inner_val_ids,
                    "test_ids": test_ids,
                    "pebg_config": pebg_cfg,
                    "pebg_seed": seed_bundle["pebg_seed"],
                    "fold_dir": run_dir / "folds" / f"fold_{fold_id}",
                    "cfg": resolved["model_config"],
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "min_seq_len": (
                        args.min_seq_len
                        if args.min_seq_len is not None
                        else manifest["min_seq_len"]
                    ),
                    "max_seq_len": (
                        args.max_seq_len
                        if args.max_seq_len is not None
                        else manifest["max_seq_len"]
                    ),
                    "train_seed": seed_bundle["model_seed"],
                    "inner_seed": seed_bundle["inner_split_seed"],
                    "seed_metadata": seed_bundle,
                    "inner_val_ratio": args.inner_val_ratio,
                    "device": args.device,
                    "save_diagnostics": args.diagnostics == "full",
                }
            )

        fold_metrics: list[dict] = []
        pending_jobs = [job for job in jobs if not _fold_reusable(job["fold_dir"], job)]
        for job in pending_jobs:
            if _fold_complete(job["fold_dir"], job["save_diagnostics"]):
                raise ValueError(
                    f"Completed fold {job['fold_dir']} does not match the "
                    "requested config, split, or seed policy. Use a new --tag."
                )
        if pending_jobs:
            pebg_device = _resolve_device(args.device)
            logger.info("Pre-computing PEBG for %d pending folds.", len(pending_jobs))
            for job in pending_jobs:
                job["pebg_path"] = _prepare_fold_pebg(job, pebg_device)
        if args.fold_workers <= 1:
            XKT, get_dataloaders = _load_family(resolved["model"])
            device = _resolve_device(args.device)
            logger.info("Main process using device %s", _device_description(device))
            for job in jobs:
                if _fold_reusable(job["fold_dir"], job):
                    logger.info("Fold %d already complete; reusing artifacts.", job["fold_id"])
                    metrics = _jsonable_metrics(job["fold_dir"] / "fold_metrics.json")
                    fold_metrics.append({"fold_id": job["fold_id"], "skipped": True, **metrics})
                    continue
                if _fold_complete(job["fold_dir"], job["save_diagnostics"]):
                    raise ValueError(
                        f"Completed fold {job['fold_dir']} does not match the "
                        "requested config, split, or seed policy. Use a new --tag."
                    )
                metrics = _execute_fold_job(job, XKT, get_dataloaders, device)
                fold_metrics.append({"fold_id": job["fold_id"], "skipped": False, **metrics})
        else:
            max_workers = min(args.fold_workers, len(jobs))
            logger.info("Running %d folds with %d worker processes", len(jobs), max_workers)
            mp_context = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_context) as executor:
                futures = [executor.submit(_run_fold_job, job) for job in jobs]
                for future in as_completed(futures):
                    fold_metrics.append(future.result())

        fold_metrics = sorted(fold_metrics, key=lambda row: row["fold_id"])
        summary = {
            "tag": run_tag,
            "dataset": args.dataset,
            "ablation_id": resolved["id"],
            "description": resolved["description"],
            "model": resolved["model"],
            "model_config": resolved["model_config"],
            **_summarise_folds(fold_metrics),
        }
        _save_json(run_dir / "summary_metrics.json", summary)
        logger.info(
            "Completed %s: mean global AUC=%s",
            resolved["id"],
            summary["auc_global"]["mean"] if summary["auc_global"] else "n/a",
        )
        return {"run_dir": str(run_dir), "summary": summary}
    finally:
        _remove_file_logger(file_handler)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed XKT/e-XKT ablation evaluation.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=Path, help="Run one ablation JSON config.")
    group.add_argument(
        "--config-dir",
        type=Path,
        help="Run every *.json config in this directory.",
    )
    parser.add_argument(
        "--dataset", choices=DATASET_CHOICES, default=None,
        help="Dataset for a new manifest, or compatibility check for an existing one.",
    )
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--pebg-config", type=Path, default=DEFAULT_PEBG_CONFIG)
    parser.add_argument(
        "--xkt-best-config",
        type=Path,
        default=None,
        help="Override base_best_config for every XKT ablation definition.",
    )
    parser.add_argument(
        "--exkt-best-config",
        type=Path,
        default=None,
        help="Override base_best_config for every e-XKT ablation definition.",
    )
    parser.add_argument("--pool", choices=["tune", "eval"], default="eval")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--repetition-seed",
        type=int,
        default=None,
        help=(
            "Declared seed root for a repeated evaluation. When supplied, "
            "independent inner-split, PEBG, and model seeds are derived per fold. "
            "Omit to preserve historical --seed behaviour."
        ),
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-folds", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument("--pebg-epochs", type=int, default=None, help="Optional smoke-test override.")
    parser.add_argument("--min-seq-len", type=int, default=None, help="Optional smoke-test sequence minimum override.")
    parser.add_argument("--max-seq-len", type=int, default=None, help="Optional smoke-test sequence cap override.")
    parser.add_argument("--fold-workers", type=int, default=1)
    parser.add_argument("--inner-val-ratio", type=float, default=DEFAULT_INNER_VAL_RATIO)
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help=(
            "Override output tag for --config. With --config-dir, this names "
            "the batch folder and individual ablations are written inside it."
        ),
    )
    parser.add_argument(
        "--diagnostics",
        choices=["full", "none"],
        default="full",
        help="Save full inspect-style held-out fold diagnostics by default.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a resolved model config value. VALUE is parsed as JSON when possible.",
    )
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        metavar="GLOB",
        help=(
            "With --config-dir, run only filenames matching this glob. "
            "Repeat to combine patterns; default runs every *.json."
        ),
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="GLOB",
        help=(
            "With --config-dir, skip filenames matching this glob. "
            "Repeat to combine patterns."
        ),
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    if args.split_manifest is None:
        args.dataset = normalise_dataset(args.dataset)
        args.split_manifest = (
            Path("outputs") / "cv" / "splits" / f"{args.dataset}_seed42.json"
        )
    elif args.split_manifest.exists():
        manifest_metadata = _load_manifest(args.split_manifest)
        args.dataset = resolve_artifact_dataset(
            manifest_metadata, args.dataset, str(args.split_manifest)
        )
    else:
        args.dataset = normalise_dataset(args.dataset)
    dataset_paths = resolve_dataset_paths(
        args.dataset, ROOT, processed_dir=args.processed_dir
    )
    args.processed_dir = dataset_paths.processed_dir
    logger.info("Dataset: %s | processed data: %s", args.dataset, args.processed_dir)
    if args.fold_workers < 1:
        raise SystemExit("--fold-workers must be >= 1.")
    if args.repetition_seed is not None and args.repetition_seed < 0:
        raise SystemExit("--repetition-seed must be non-negative.")
    if args.inner_val_ratio <= 0 or args.inner_val_ratio >= 0.5:
        raise SystemExit("--inner-val-ratio must be > 0 and < 0.5.")
    if args.min_seq_len is not None and args.min_seq_len < 1:
        raise SystemExit("--min-seq-len must be >= 1.")
    if args.max_seq_len is not None and args.max_seq_len < 1:
        raise SystemExit("--max-seq-len must be >= 1.")
    if (
        args.min_seq_len is not None
        and args.max_seq_len is not None
        and args.min_seq_len > args.max_seq_len
    ):
        raise SystemExit("--min-seq-len cannot exceed --max-seq-len.")
    if args.device in {"auto", "cuda"} and args.fold_workers > 1 and torch.cuda.is_available():
        logger.warning(
            "Parallel CUDA folds may over-subscribe GPU memory. Use --device cpu "
            "or lower --fold-workers if this becomes unstable."
        )
    if not args.split_manifest.exists():
        default_for_dataset = (
            Path("outputs") / "cv" / "splits" / f"{args.dataset}_seed42.json"
        )
        if args.split_manifest == default_for_dataset:
            from cv_splits import build_manifest

            logger.info(
                "Split manifest not found at %s; creating the default 30/70, "
                "5-fold, seed-42 manifest.",
                args.split_manifest,
            )
            manifest = build_manifest(
                processed_dir=args.processed_dir,
                seed=42,
                tune_ratio=0.30,
                n_folds=5,
                min_seq_len=10,
                max_seq_len=200,
                n_bins=4,
                dataset=args.dataset,
            )
            args.split_manifest.parent.mkdir(parents=True, exist_ok=True)
            _save_json(args.split_manifest, manifest)
        else:
            raise SystemExit(f"Split manifest not found: {args.split_manifest}")

    if args.repetition_seed is not None:
        repetition_manifest = _load_manifest(args.split_manifest)
        if repetition_manifest.get("repetition_seed") != args.repetition_seed:
            raise SystemExit(
                "--repetition-seed must match repetition_seed in the derived "
                f"manifest ({repetition_manifest.get('repetition_seed')!r})."
            )
        if not repetition_manifest.get("pool_membership_preserved", False):
            raise SystemExit(
                "Repeated evaluation requires a manifest derived with fixed "
                "tuning/evaluation pool membership."
            )
        if args.pool != "eval":
            raise SystemExit("Repeated evaluation is defined only for --pool eval.")

    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.config:
        args.batch_dir = None
        results = [run_ablation(args.config, args)]
    else:
        config_paths = sorted(args.config_dir.glob("*.json"))
        if args.include:
            config_paths = [
                path
                for path in config_paths
                if any(fnmatch.fnmatch(path.name, pattern) for pattern in args.include)
            ]
        if args.exclude:
            config_paths = [
                path
                for path in config_paths
                if not any(
                    fnmatch.fnmatch(path.name, pattern)
                    for pattern in args.exclude
                )
            ]
        if not config_paths:
            filters = []
            if args.include:
                filters.append(f"matching {args.include}")
            if args.exclude:
                filters.append(f"excluding {args.exclude}")
            detail = f" ({'; '.join(filters)})" if filters else ""
            raise SystemExit(
                f"No JSON configs found under {args.config_dir}{detail}"
            )
        batch_tag = args.tag or f"batch_{datetime.now().strftime('%Y-%m-%dT%H-%M-%S')}"
        batch_dir = args.output_root / "ablations" / batch_tag
        batch_dir.mkdir(parents=True, exist_ok=True)
        args.batch_dir = batch_dir

        existing_metadata = {}
        metadata_path = batch_dir / "batch_metadata.json"
        if metadata_path.exists():
            existing_metadata = _load_json(metadata_path)

        existing_configs = existing_metadata.get("configs", [])
        new_configs = [str(path) for path in config_paths]
        merged_configs = [*existing_configs]
        for cfg in new_configs:
            if cfg not in merged_configs:
                merged_configs.append(cfg)

        _save_json(
            metadata_path,
            {
                **existing_metadata,
                "tag": batch_tag,
                "dataset": args.dataset,
                "created_at": existing_metadata.get(
                    "created_at", datetime.now().isoformat(timespec="seconds")
                ),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "config_dir": str(args.config_dir),
                "split_manifest": str(args.split_manifest),
                "processed_dir": str(args.processed_dir),
                "pool": args.pool,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "repetition_seed": args.repetition_seed,
                "device": args.device,
                "fold_workers": args.fold_workers,
                "pebg_train_scope": PEBG_TRAIN_SCOPE,
                "pebg_config": str(args.pebg_config),
                "pebg_epochs_override": args.pebg_epochs,
                "diagnostics": args.diagnostics,
                "configs": merged_configs,
            },
        )

        results = [run_ablation(path, args) for path in config_paths]

        existing_summary = {}
        summary_path = batch_dir / "batch_summary.json"
        if summary_path.exists():
            existing_summary = _load_json(summary_path)

        existing_runs = existing_summary.get("runs", []) if isinstance(existing_summary.get("runs", []), list) else []
        existing_ids = {str(run.get("ablation_id")) for run in existing_runs if run.get("ablation_id") is not None}
        new_runs = []
        for row in results:
            ablation_id = str(row["summary"]["ablation_id"])
            if ablation_id in existing_ids:
                continue
            new_runs.append(
                {
                    "run_dir": row["run_dir"],
                    "ablation_id": ablation_id,
                    "tag": row["summary"]["tag"],
                    "model": row["summary"]["model"],
                    "auc_global": row["summary"]["auc_global"],
                    "auc_macro": row["summary"]["auc_macro"],
                }
            )
            existing_ids.add(ablation_id)
        batch_summary = {
            "created_at": existing_summary.get(
                "created_at", datetime.now().isoformat(timespec="seconds")
            ),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "tag": batch_tag,
            "config_dir": str(args.config_dir),
            "runs": [*existing_runs, *new_runs],
        }
        out = summary_path
        _save_json(out, batch_summary)
        logger.info("Batch summary saved to %s", out)


if __name__ == "__main__":
    mp.freeze_support()
    main()
