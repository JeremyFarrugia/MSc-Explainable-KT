"""
Optuna tuning runner for XKT/e-XKT with fold-specific PEBG.

This runner intentionally avoids processed/pebg_embeddings.pt. For every
fold, it trains or reuses a PEBG embedding built from that fold's training
students only, then passes that path into the model data loader.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import math
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from preprocessing.pebg import run_pebg
from dataset_support import (
    DATASET_CHOICES,
    checkpoint_metadata,
    resolve_artifact_dataset,
    resolve_dataset_paths,
)


ROOT = Path(__file__).resolve().parent
EMBED_DIM = 64
STATE_DIM = 128
D_K = 64
N_HEADS = 4
D_C = 64
D_A = 128
KMP_WINDOW = 18
GRAD_CLIP = 1.0

logger = logging.getLogger("cv_tune")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def _load_manifest(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _pool_folds(manifest: dict, pool: str, max_folds: int | None = None) -> list[int]:
    folds = sorted({
        int(s["fold_id"])
        for s in manifest["students"]
        if s["pool"] == pool
    })
    return folds[:max_folds] if max_folds is not None else folds


def _fold_student_ids(manifest: dict, pool: str, fold_id: int) -> tuple[list[int], list[int]]:
    train_ids = [
        int(s["student_id"])
        for s in manifest["students"]
        if s["pool"] == pool and int(s["fold_id"]) != fold_id
    ]
    val_ids = [
        int(s["student_id"])
        for s in manifest["students"]
        if s["pool"] == pool and int(s["fold_id"]) == fold_id
    ]
    if not train_ids or not val_ids:
        raise ValueError(f"Fold {fold_id} in pool {pool} has empty train or validation set.")
    return sorted(train_ids), sorted(val_ids)


def _load_family(model_name: str):
    model_dir = ROOT / ("e-xkt" if model_name == "e-xkt" else "xkt")
    for name in list(sys.modules):
        if name in {"xkt", "data", "modules"} or name.startswith("modules."):
            sys.modules.pop(name, None)
    sys.path.insert(0, str(model_dir))
    try:
        model_mod = importlib.import_module("xkt")
        data_mod = importlib.import_module("data")
    finally:
        sys.path.pop(0)
    return model_mod.XKT, data_mod.get_dataloaders


def _load_pebg_into_model(
    model: nn.Module,
    pebg_emb: torch.Tensor,
    target_dim: int,
    device: torch.device,
    freeze: bool = True,
) -> None:
    src_dim = pebg_emb.shape[1]
    if src_dim != target_dim:
        proj = nn.Linear(src_dim, target_dim, bias=False)
        nn.init.xavier_uniform_(proj.weight)
        with torch.no_grad():
            pebg_emb = proj(pebg_emb)
    model.mfe.load_pretrained_qid_embedding(pebg_emb.to(device), freeze=freeze)


def _load_pebg_config(path: Path, pebg_epochs: int | None = None) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if pebg_epochs is not None:
        cfg["epochs"] = pebg_epochs
    return {
        "epochs": int(cfg.get("epochs", 30)),
        "d_v": int(cfg.get("dim_v", cfg.get("d_v", 64))),
        "d": int(cfg.get("dim_e", cfg.get("d", 64))),
        "lam": float(cfg.get("lam", 0.5)),
        "lr": float(cfg.get("lr", 0.001)),
        "batch_size": int(cfg.get("batch_size", 256)),
        "dropout_p": float(cfg.get("dropout", cfg.get("dropout_p", 0.5))),
    }


def _hash_payload(payload: dict) -> str:
    data = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:12]


def ensure_fold_pebg(
    processed_dir: Path,
    study_dir: Path,
    model_name: str,
    pool: str,
    fold_id: int,
    train_ids: list[int],
    pebg_config: dict,
    device: torch.device,
    seed: int,
    dataset: str = "assist2009",
) -> Path:
    payload = {
        "pebg_cache_version": 2,
        "dataset": dataset,
        "model": model_name,
        "pool": pool,
        "fold_id": fold_id,
        "train_ids": train_ids,
        "pebg_config": pebg_config,
        "seed": seed,
    }
    cache_key = _hash_payload(payload)
    pebg_dir = (
        study_dir / "pebg_cache" / model_name / pool / f"fold_{fold_id}_{cache_key}"
    )
    pebg_path = pebg_dir / "pebg_embeddings.pt"

    if pebg_path.exists():
        return pebg_path

    pebg_dir.mkdir(parents=True, exist_ok=True)
    logs = pd.read_csv(processed_dir / "student_logs.csv")
    train_logs = logs[logs["student_id"].isin(train_ids)].copy()
    train_logs.to_csv(pebg_dir / "student_logs_train.csv", index=False)
    with (pebg_dir / "pebg_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)

    logger.info(
        "Training fold-specific PEBG: model=%s pool=%s fold=%d students=%d",
        model_name, pool, fold_id, len(train_ids),
    )
    torch.manual_seed(seed)
    np.random.seed(seed)
    run_pebg(
        processed_dir=processed_dir,
        output_path=pebg_path,
        device=device,
        train_logs=train_logs,
        dataset=dataset,
        **pebg_config,
    )
    return pebg_path


def suggest_config(trial, model_name: str) -> dict:
    cfg = {
        "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-4, log=True),
        "c_theta": trial.suggest_categorical("c_theta", [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]),
    }
    if model_name == "e-xkt":
        cfg.update({
            "lambda_rt": trial.suggest_categorical("lambda_rt", [0.05, 0.1, 0.25, 0.5]),
            "lambda_item_disc_mean": trial.suggest_categorical(
                "lambda_item_disc_mean",
                [0.005, 0.01, 0.05, 0.1], # Exclude 0 - We must force the model to use item discrimination to get meaningful diagnostics
            ),
            "use_item_disc": True,
            "use_dina": True,
            "use_aux_time": True,
            "use_rt_in_amp": True,
            "use_engagement": True,
            "eng_hidden_dim": 64,
            "guess_ceiling": 0.15,
            "rpe_gradient_policy": "detached",
            "forgetting_mode": "global",
            "forgetting_gradient_policy": "detached",
            "tanh_difficulty": False,
        })
    else:
        cfg.update({
            "softmax_slp": False,
            "normalise_slp": False,
        })
    return cfg


def _instantiate_model(model_name: str, XKT, meta: dict, cfg: dict) -> nn.Module:
    kwargs = dict(
        num_questions=meta["num_questions"],
        num_concepts=meta["num_kcs"],
        num_concept_combos=meta["num_combos"],
        embed_dim=EMBED_DIM,
        state_dim=STATE_DIM,
        d_k=D_K,
        n_heads=N_HEADS,
        d_c=D_C,
        d_a=D_A,
        attr_dim=meta["attr_dim"],
        kmp_window=KMP_WINDOW,
        c_theta=cfg["c_theta"],
    )
    if model_name == "e-xkt":
        kwargs.update(
            use_engagement=cfg["use_engagement"],
            use_aux_time=cfg["use_aux_time"],
            use_rt_in_amp=cfg["use_rt_in_amp"],
            eng_hidden_dim=cfg["eng_hidden_dim"],
            use_dina=cfg["use_dina"],
            use_item_disc=cfg["use_item_disc"],
            guess_ceiling=cfg.get("guess_ceiling", 0.15),
            rpe_gradient_policy=cfg.get("rpe_gradient_policy", "detached"),
            forgetting_mode=cfg.get("forgetting_mode", "global"),
            forgetting_gradient_policy=cfg.get(
                "forgetting_gradient_policy", "detached"
            ),
            tanh_difficulty=cfg.get("tanh_difficulty", False),
            kc_attention_mode=cfg.get("kc_attention_mode", "hard"),
            kc_recency_mode=cfg.get("kc_recency_mode", "expert"),
        )
    else:
        kwargs.update(
            softmax_slp=cfg["softmax_slp"],
            normalise_slp=cfg["normalise_slp"],
        )
    return XKT(**kwargs)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device, model_name: str) -> dict:
    model.eval()
    all_probs: list[float] = []
    all_targets: list[float] = []
    per_student_aucs: list[float] = []
    total_loss = 0.0
    total_steps = 0
    rt_mse_sum = 0.0
    rt_mse_steps = 0
    item_disc_sum = 0.0
    item_disc_steps = 0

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
                q_ids, responses, concepts, co_idx, t_intvl, attrs,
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

        all_probs.extend(pm.cpu().tolist())
        all_targets.extend(t.cpu().tolist())

        if model_name == "e-xkt" and rt_preds is not None and rt_seq is not None:
            rt_mask = mask & (rt_seq.abs() > 1e-6)
            if rt_mask.sum() > 0:
                rt_mse_sum += (rt_preds[rt_mask] - rt_seq[rt_mask]).pow(2).sum().item()
                rt_mse_steps += int(rt_mask.sum().item())
            if "item_disc" in diagnostics:
                item_disc = diagnostics["item_disc"][mask]
                item_disc_sum += item_disc.sum().item()
                item_disc_steps += int(item_disc.numel())

        for b in range(p.shape[0]):
            s_mask = mask[b]
            if s_mask.sum() < 2:
                continue
            s_tgt = targets[b][s_mask].cpu().tolist()
            s_prob = p[b][s_mask].cpu().tolist()
            if len(set(s_tgt)) > 1:
                per_student_aucs.append(roc_auc_score(s_tgt, s_prob))

    global_auc = roc_auc_score(all_targets, all_probs) if len(set(all_targets)) > 1 else float("nan")
    metrics = {
        "loss": total_loss / max(total_steps, 1),
        "auc_global": float(global_auc),
        "auc_macro": float(np.mean(per_student_aucs)) if per_student_aucs else float("nan"),
        "rt_mse": rt_mse_sum / rt_mse_steps if rt_mse_steps > 0 else None,
        "item_disc_mean": item_disc_sum / item_disc_steps if item_disc_steps > 0 else None,
        "n_steps": total_steps,
        "n_macro_students": len(per_student_aucs),
    }
    model.train()
    return metrics


def train_one_fold(
    model_name: str,
    XKT,
    get_dataloaders,
    processed_dir: Path,
    train_ids: list[int],
    val_ids: list[int],
    pebg_path: Path,
    fold_dir: Path,
    cfg: dict,
    epochs: int,
    batch_size: int,
    min_seq_len: int,
    max_seq_len: int,
    seed: int,
    device: torch.device,
    dataset: str = "assist2009",
) -> dict:
    if pebg_path.resolve() == (processed_dir / "pebg_embeddings.pt").resolve():
        raise RuntimeError("CV tuning must not use processed/pebg_embeddings.pt.")

    torch.manual_seed(seed)
    np.random.seed(seed)
    fold_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _, meta = get_dataloaders(
        processed_dir=processed_dir,
        pebg_path=pebg_path,
        dataset=dataset,
        max_seq_len=max_seq_len,
        min_seq_len=min_seq_len,
        batch_size=batch_size,
        seed=seed,
        train_student_ids=train_ids,
        val_student_ids=val_ids,
        test_student_ids=val_ids,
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
    best_auc = -1.0
    best_metrics: dict[str, Any] = {}
    best_epoch = 0
    checkpoint = fold_dir / "checkpoint.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_steps = 0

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
                need_disc_diag = cfg["lambda_item_disc_mean"] > 0.0
                if need_disc_diag:
                    probs, rt_preds, diagnostics = model(
                        q_ids, responses, concepts, co_idx, t_intvl, attrs,
                        rt_seq=rt_seq,
                        return_diagnostics=True,
                    )
                else:
                    probs, rt_preds = model(
                        q_ids, responses, concepts, co_idx, t_intvl, attrs,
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

                loss = (
                    loss
                    + cfg["lambda_rt"] * loss_time
                    + cfg["lambda_item_disc_mean"] * loss_item_disc
                )

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            train_loss_sum += loss_correct.sum().item()
            train_steps += int(mask.sum().item())

        val_metrics = evaluate(model, val_loader, device, model_name)
        train_loss = train_loss_sum / max(train_steps, 1)
        row = {"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)

        if val_metrics["auc_global"] > best_auc:
            best_auc = val_metrics["auc_global"]
            best_epoch = epoch
            best_metrics = val_metrics
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "dataset": dataset,
                    "config": cfg,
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

    metrics = {
        "dataset": dataset,
        "best_epoch": best_epoch,
        "best_val_auc_global": best_auc,
        "best_val_metrics": best_metrics,
        "n_train_students": meta["n_train"],
        "n_val_students": meta["n_val"],
        "pebg_path": str(pebg_path),
        "checkpoint": str(checkpoint),
    }
    with (fold_dir / "training_history.json").open("w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2, default=_json_default)
    with (fold_dir / "fold_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=_json_default)
    with (fold_dir / "fold_config.json").open("w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, default=_json_default)
    with (fold_dir / "student_split.json").open("w", encoding="utf-8") as fh:
        json.dump({"train_ids": train_ids, "val_ids": val_ids}, fh, indent=2)

    return metrics


def _run_fold_job(job: dict) -> dict:
    """Run one fold in a worker process for fold-level parallelism."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    XKT, get_dataloaders = _load_family(job["model_name"])
    device = _resolve_device(job["device"])
    logger.info("Fold worker %d using device %s", job["fold_id"], _device_description(device))

    pebg_path = ensure_fold_pebg(
        processed_dir=job["processed_dir"],
        study_dir=job["study_dir"],
        model_name=job["model_name"],
        pool=job["pool"],
        fold_id=job["fold_id"],
        train_ids=job["train_ids"],
        pebg_config=job["pebg_config"],
        device=device,
        seed=job["pebg_seed"],
        dataset=job["dataset"],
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
        min_seq_len=job["min_seq_len"],
        max_seq_len=job["max_seq_len"],
        seed=job["train_seed"],
        device=device,
        dataset=job["dataset"],
    )
    return {"fold_id": job["fold_id"], **metrics}


def objective_factory(args: argparse.Namespace, study, XKT, get_dataloaders, manifest: dict):
    processed_dir = args.processed_dir
    study_dir = args.study_dir
    pebg_cfg = _load_pebg_config(args.pebg_config, pebg_epochs=args.pebg_epochs)
    device = _resolve_device(args.device)
    folds = _pool_folds(manifest, args.pool, args.max_folds)

    def objective(trial) -> float:
        cfg = suggest_config(trial, args.model)
        trial_dir = study_dir / "runs" / f"trial_{trial.number:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        fold_metrics: list[dict] = []

        with (trial_dir / "trial_config.json").open("w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=2, default=_json_default)

        fold_jobs: list[dict] = []
        for fold_id in folds:
            train_ids, val_ids = _fold_student_ids(manifest, args.pool, fold_id)
            fold_jobs.append({
                "model_name": args.model,
                "dataset": args.dataset,
                "processed_dir": processed_dir,
                "study_dir": study_dir,
                "pool": args.pool,
                "fold_id": fold_id,
                "train_ids": train_ids,
                "val_ids": val_ids,
                "pebg_config": pebg_cfg,
                "pebg_seed": args.seed + fold_id,
                "fold_dir": trial_dir / f"fold_{fold_id}",
                "cfg": cfg,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "min_seq_len": manifest["min_seq_len"],
                "max_seq_len": manifest["max_seq_len"],
                "train_seed": args.seed + trial.number * 100 + fold_id,
                "device": args.device,
            })

        if args.fold_workers <= 1:
            for job in fold_jobs:
                logger.info(
                    "Trial %d fold %d/%d config=%s",
                    trial.number, job["fold_id"], folds[-1], cfg,
                )
                pebg_path = ensure_fold_pebg(
                    processed_dir=job["processed_dir"],
                    study_dir=job["study_dir"],
                    model_name=job["model_name"],
                    pool=job["pool"],
                    fold_id=job["fold_id"],
                    train_ids=job["train_ids"],
                    pebg_config=job["pebg_config"],
                    device=device,
                    seed=job["pebg_seed"],
                    dataset=job["dataset"],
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
                    min_seq_len=job["min_seq_len"],
                    max_seq_len=job["max_seq_len"],
                    seed=job["train_seed"],
                    device=device,
                    dataset=job["dataset"],
                )
                fold_metrics.append({"fold_id": job["fold_id"], **metrics})
        else:
            max_workers = min(args.fold_workers, len(fold_jobs))
            logger.info(
                "Trial %d running %d folds with %d worker processes",
                trial.number, len(fold_jobs), max_workers,
            )
            # CUDA cannot be safely re-initialised in forked subprocesses.
            # Use spawn for all fold workers so --device cuda works with
            # --fold-workers > 1 on Linux.
            mp_context = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_context) as executor:
                futures = [executor.submit(_run_fold_job, job) for job in fold_jobs]
                for future in as_completed(futures):
                    fold_metrics.append(future.result())

        fold_metrics = sorted(fold_metrics, key=lambda row: row["fold_id"])

        aucs = [m["best_val_metrics"]["auc_global"] for m in fold_metrics]
        macros = [m["best_val_metrics"]["auc_macro"] for m in fold_metrics]
        losses = [m["best_val_metrics"]["loss"] for m in fold_metrics]
        rt_mses = [
            m["best_val_metrics"]["rt_mse"]
            for m in fold_metrics
            if m["best_val_metrics"]["rt_mse"] is not None
        ]
        item_disc = [
            m["best_val_metrics"]["item_disc_mean"]
            for m in fold_metrics
            if m["best_val_metrics"]["item_disc_mean"] is not None
        ]

        summary = {
            "mean_auc_global": float(np.mean(aucs)),
            "std_auc_global": float(np.std(aucs)),
            "mean_auc_macro": float(np.nanmean(macros)),
            "mean_loss": float(np.mean(losses)),
            "mean_rt_mse": float(np.mean(rt_mses)) if rt_mses else None,
            "mean_item_disc": float(np.mean(item_disc)) if item_disc else None,
            "folds": fold_metrics,
        }
        with (trial_dir / "trial_metrics.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, default=_json_default)

        trial.set_user_attr("fold_metrics", fold_metrics)
        trial.set_user_attr("mean_auc_macro", summary["mean_auc_macro"])
        trial.set_user_attr("mean_loss", summary["mean_loss"])
        trial.set_user_attr("mean_rt_mse", summary["mean_rt_mse"])
        trial.set_user_attr("mean_item_disc", summary["mean_item_disc"])
        return summary["mean_auc_global"]

    return objective


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _device_description(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        index = device.index if device.index is not None else torch.cuda.current_device()
        return f"{device} ({torch.cuda.get_device_name(index)})"
    return str(device)


def _remaining_trial_budget(study, target_trials: int) -> int:
    existing_trials = len(study.trials)
    remaining = max(target_trials - existing_trials, 0)
    logger.info(
        "Study trial budget: target=%d existing=%d remaining=%d",
        target_trials,
        existing_trials,
        remaining,
    )
    return remaining


def save_best_config(args: argparse.Namespace, study) -> Path:
    cfg = suggest_config(_FrozenTrialParams(study.best_params), args.model)
    payload = {
        "dataset": args.dataset,
        "model": args.model,
        "study_name": args.study_name,
        "objective": "mean validation global AUC across folds",
        "best_trial": study.best_trial.number,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "resolved_config": cfg,
        "split_manifest": str(args.split_manifest),
        "pool": args.pool,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "fold_workers": args.fold_workers,
        "kmp_window": KMP_WINDOW,
        "pebg_config": str(args.pebg_config),
        "pebg_effective_config": _load_pebg_config(args.pebg_config, args.pebg_epochs),
        "pebg_epochs_override": args.pebg_epochs,
    }
    out = args.study_dir / "best_config.json"
    with out.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)

    index_dir = args.output_root / "best_configs"
    index_dir.mkdir(parents=True, exist_ok=True)
    with (index_dir / f"{args.study_name}_best.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)
    return out


def write_study_metadata(args: argparse.Namespace, manifest: dict) -> None:
    args.study_dir.mkdir(parents=True, exist_ok=True)
    with (args.study_dir / "split_manifest_snapshot.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, default=_json_default)

    with args.pebg_config.open("r", encoding="utf-8") as fh:
        pebg_raw = json.load(fh)
    with (args.study_dir / "pebg_config_snapshot.json").open("w", encoding="utf-8") as fh:
        json.dump(pebg_raw, fh, indent=2, default=_json_default)

    metadata = {
        "dataset": args.dataset,
        "study_name": args.study_name,
        "model": args.model,
        "storage": str(args.study_dir / "study.db"),
        "split_manifest": str(args.split_manifest),
        "processed_dir": str(args.processed_dir),
        "output_root": str(args.output_root),
        "study_dir": str(args.study_dir),
        "pool": args.pool,
        "n_trials": args.n_trials,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": args.device,
        "fold_workers": args.fold_workers,
        "max_folds": args.max_folds,
        "pebg_config": str(args.pebg_config),
        "pebg_effective_config": _load_pebg_config(args.pebg_config, args.pebg_epochs),
        "pebg_epochs_override": args.pebg_epochs,
    }
    with (args.study_dir / "run_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, default=_json_default)


class _FrozenTrialParams:
    """Tiny adapter so suggest_config can materialise a best config."""

    def __init__(self, params: dict):
        self.params = params

    def suggest_float(self, name: str, *_args, **_kwargs):
        return self.params[name]

    def suggest_categorical(self, name: str, _choices):
        return self.params[name]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna CV tuning for XKT/e-XKT.")
    parser.add_argument("--model", choices=["xkt", "e-xkt"], required=True)
    parser.add_argument(
        "--dataset", choices=DATASET_CHOICES, default=None,
        help="Optional compatibility check; normally inferred from the split manifest.",
    )
    parser.add_argument("--study-name", required=True)
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=Path("outputs") / "cv")
    parser.add_argument(
        "--study-dir",
        type=Path,
        default=None,
        help="Optional self-contained study folder. Defaults to outputs/cv/studies/<study-name>/.",
    )
    parser.add_argument("--pebg-config", type=Path, default=Path("configs") / "pebg.json")
    parser.add_argument("--pool", choices=["tune", "eval"], default="tune")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-folds", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument("--pebg-epochs", type=int, default=None, help="Optional smoke-test override.")
    parser.add_argument(
        "--fold-workers",
        type=int,
        default=1,
        help="Number of CV folds to run concurrently within each trial. Use 5 to run all folds at once.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        import optuna
    except ImportError as exc:
        raise SystemExit("optuna is not installed. Install requirements.txt first.") from exc

    args = parse_args()
    logger.info(
        "Torch CUDA available=%s device_count=%d requested_device=%s",
        torch.cuda.is_available(),
        torch.cuda.device_count(),
        args.device,
    )
    if args.study_dir is None:
        args.study_dir = args.output_root / "studies" / args.study_name
    if args.fold_workers < 1:
        raise SystemExit("--fold-workers must be >= 1.")
    if args.fold_workers > 1 and args.device in {"auto", "cuda"} and torch.cuda.is_available():
        logger.warning(
            "Running parallel folds on CUDA may over-subscribe GPU memory. "
            "Use --device cpu or lower --fold-workers if this becomes unstable."
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.study_dir.mkdir(parents=True, exist_ok=True)

    manifest = _load_manifest(args.split_manifest)
    args.dataset = resolve_artifact_dataset(
        manifest, args.dataset, str(args.split_manifest)
    )
    dataset_paths = resolve_dataset_paths(
        args.dataset, ROOT, processed_dir=args.processed_dir
    )
    args.processed_dir = dataset_paths.processed_dir
    logger.info("Dataset: %s | processed data: %s", args.dataset, args.processed_dir)
    write_study_metadata(args, manifest)
    XKT, get_dataloaders = _load_family(args.model)
    storage_path = (args.study_dir / "study.db").resolve()
    storage_uri = "sqlite:///" + str(storage_path).replace("\\", "/")

    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage_uri,
        direction="maximize",
        load_if_exists=True,
        pruner=optuna.pruners.NopPruner(),
    )
    objective = objective_factory(args, study, XKT, get_dataloaders, manifest)
    remaining_trials = _remaining_trial_budget(study, args.n_trials)
    if remaining_trials > 0:
        study.optimize(objective, n_trials=remaining_trials)
    else:
        logger.info(
            "Study already has at least %d trials; skipping optimization.",
            args.n_trials,
        )

    best_path = save_best_config(args, study)
    logger.info("------------------------------------------------")
    logger.info("Study completed: %d finished trials", len(study.trials))
    logger.info("Best config saved to %s", best_path)
    logger.info("Best trial %d mean global AUC %.5f", study.best_trial.number, study.best_value)


if __name__ == "__main__":
    main()
