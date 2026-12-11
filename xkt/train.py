"""
XKT Training Script
===================
Entry point:   python xkt/train.py   (run from repository root)

Architecture hyper-parameters follow Section V-A of the paper:
  embed_dim  (d_q) = 64
  state_dim  (d_m) = 128
  d_k = 64, n_heads = 4, d_c = 64, d_a = 128, kmp_window = 18

PEBG embeddings (dim_e = 128) are projected to d_q = 64 via a random
Xavier-initialised linear map before loading into the model's qid_prembed
table.  The projected weights are then fine-tuned during training.

Loss: BCELoss (XKT already applies sigmoid internally → outputs probabilities).
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

# Allow bare module imports used inside xkt/xkt.py / xkt/modules/*
sys.path.insert(0, str(Path(__file__).parent))

from xkt import XKT  # noqa: E402 — must come after sys.path update

sys.path.pop(0)

# data pipeline lives in the same directory as this script
_REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_REPO_ROOT))
from data import get_dataloaders  # noqa: E402

# config loader lives at the repository root
from config_loader import load_config  # noqa: E402
from dataset_support import (  # noqa: E402
    DATASET_CHOICES,
    checkpoint_metadata,
    normalise_dataset,
    resolve_dataset_paths,
)
sys.path.pop(0)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

PROCESSED_DIR = Path(__file__).parent.parent / "processed"
PEBG_PATH     = PROCESSED_DIR / "pebg_embeddings.pt"
OUTPUT_ROOT   = Path(__file__).parent.parent / "outputs" / "xkt"

# Paper Section V-A hyper-parameters
EMBED_DIM  = 64
STATE_DIM  = 128
D_K        = 64
N_HEADS    = 4
D_C        = 64
D_A        = 128
KMP_WINDOW = 18

# Training defaults
EPOCHS      = 50
BATCH_SIZE  = 32
LR          = 1e-3
WEIGHT_DECAY = 1e-5
GRAD_CLIP   = 1.0
MAX_SEQ_LEN = 200
MIN_SEQ_LEN = 10
SEED        = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_pebg_into_model(
    model: XKT,
    pebg_emb: torch.Tensor,
    target_dim: int,
    device: torch.device,
    freeze: bool = False,
) -> None:
    """
    Project PEBG question embeddings from dim_e → d_q via a random
    Xavier-initialised linear map, then load as the model's qid_prembed weights.

    The projection is ephemeral (not part of the model); the projected weights
    initialise the fine-tunable embedding table.
    """
    src_dim = pebg_emb.shape[1]
    if src_dim != target_dim:
        logger.info(
            "Projecting PEBG embeddings %d → %d (Xavier linear, not part of model)",
            src_dim, target_dim,
        )
        proj = nn.Linear(src_dim, target_dim, bias=False)
        nn.init.xavier_uniform_(proj.weight)
        with torch.no_grad():
            pebg_emb = proj(pebg_emb)   # [Q, target_dim]

    model.mfe.load_pretrained_qid_embedding(pebg_emb.to(device), freeze=freeze)
    logger_text = "enabled" if not freeze else "disabled"
    logger.info("  qid_prembed initialised from PEBG (fine-tuning %s)", logger_text)


@torch.no_grad()
def _evaluate(
    model: XKT, loader, device: torch.device
) -> tuple[float, float, float]:
    """
    Return (mean BCE loss, global AUC, macro AUC) over the loader.

    global AUC  — single roc_auc_score over all predictions pooled together.
                  Long-sequence students contribute more predictions and
                  therefore more weight.
    macro AUC   — per-student roc_auc_score averaged across students (each
                  student weighted equally, regardless of sequence length).
                  Students whose sequence contains only one class label are
                  excluded from the macro average.
    """
    model.eval()

    all_probs:   list[float] = []
    all_targets: list[float] = []
    per_student_aucs: list[float] = []
    total_loss = 0.0
    total_steps = 0

    for batch in loader:
        q_ids     = batch["q_ids"].to(device)
        responses = batch["responses"].to(device)
        concepts  = batch["concept_dists"].to(device)
        co_idx    = batch["co_indices"].to(device)
        t_intvl   = batch["time_intervals"].to(device)
        attrs     = batch["attrs"].to(device)
        targets   = batch["targets"].to(device)

        probs = model(q_ids, responses, concepts, co_idx, t_intvl, attrs)
        # probs : [B, T]  probabilities in (0, 1)
        # Clamp with float32-safe epsilon (1 - 1e-7 rounds to 1.0 in float32)
        p = probs.clamp(1e-4, 1.0 - 1e-4)

        mask = targets >= 0.0                          # True for real steps
        if mask.sum() == 0:
            continue

        # Manual BCE: avoids the CUDA range assertion in nn.BCELoss
        t = targets[mask]; pm = p[mask]
        loss = -(t * torch.log(pm) + (1.0 - t) * torch.log(1.0 - pm))
        total_loss  += loss.sum().item()
        total_steps += mask.sum().item()

        # Global accumulation
        all_probs.extend(p[mask].cpu().tolist())
        all_targets.extend(targets[mask].cpu().tolist())

        # Per-student accumulation for macro AUC
        B = p.shape[0]
        for b in range(B):
            s_mask = mask[b]
            if s_mask.sum() < 2:
                continue
            s_tgt = targets[b][s_mask].cpu().tolist()
            s_prob = p[b][s_mask].cpu().tolist()
            if len(set(s_tgt)) > 1:   # need both classes to compute AUC
                per_student_aucs.append(roc_auc_score(s_tgt, s_prob))

    avg_loss   = total_loss / max(total_steps, 1)
    global_auc = roc_auc_score(all_targets, all_probs) if len(set(all_targets)) > 1 else float("nan")
    macro_auc  = float(np.mean(per_student_aucs)) if per_student_aucs else float("nan")

    model.train()
    return avg_loss, global_auc, macro_auc


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)

    args.dataset = normalise_dataset(args.dataset)
    dataset_paths = resolve_dataset_paths(
        args.dataset, _REPO_ROOT, args.processed_dir, args.pebg_path
    )
    args.processed_dir = dataset_paths.processed_dir
    args.pebg_path = dataset_paths.pebg_path
    logger.info(
        "Dataset: %s | processed data: %s", args.dataset, args.processed_dir
    )

    # ── Output directory ────────────────────────────────────────────────────
    if args.output_dir is None:
        tag = args.tag if args.tag else datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        args.output_dir = OUTPUT_ROOT / tag
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Run artifacts -> %s", args.output_dir)

    if args.checkpoint is None:
        args.checkpoint = args.output_dir / "checkpoint.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # ── Data ────────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader, meta = get_dataloaders(
        processed_dir=args.processed_dir,
        pebg_path=args.pebg_path,
        dataset=args.dataset,
        max_seq_len=args.max_seq_len,
        min_seq_len=args.min_seq_len,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    num_questions = meta["num_questions"]
    num_kcs       = meta["num_kcs"]
    num_combos    = meta["num_combos"]
    attr_dim      = meta["attr_dim"]
    pebg_emb      = meta["pebg_emb"]

    logger.info(
        "Data loaded — Q=%d | N=%d | N'=%d | attr_dim=%d",
        num_questions, num_kcs, num_combos, attr_dim,
    )
    logger.info(
        "  %d train / %d val / %d test student sequences",
        meta["n_train"], meta["n_val"], meta["n_test"],
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = XKT(
        num_questions=num_questions,
        num_concepts=num_kcs,
        num_concept_combos=num_combos,
        embed_dim=EMBED_DIM,
        state_dim=STATE_DIM,
        d_k=D_K,
        n_heads=N_HEADS,
        d_c=D_C,
        d_a=D_A,
        attr_dim=attr_dim,
        kmp_window=KMP_WINDOW,
        softmax_slp=args.softmax_slp,
        normalise_slp=args.normalise_slp,
        c_theta=args.c_theta,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("XKT model — %d trainable parameters", n_params)

    if pebg_emb is not None:
        _load_pebg_into_model(model, pebg_emb, EMBED_DIM, device, freeze=True)

    # ── Optimiser ────────────────────────────────────────────────────────────
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # ── Training ─────────────────────────────────────────────────────────────
    best_val_auc = -1.0
    best_epoch   = 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss  = 0.0
        epoch_steps = 0

        for batch in train_loader:
            q_ids     = batch["q_ids"].to(device)
            responses = batch["responses"].to(device)
            concepts  = batch["concept_dists"].to(device)
            co_idx    = batch["co_indices"].to(device)
            t_intvl   = batch["time_intervals"].to(device)
            attrs     = batch["attrs"].to(device)
            targets   = batch["targets"].to(device)

            optimizer.zero_grad()

            probs = model(q_ids, responses, concepts, co_idx, t_intvl, attrs)
            # probs : [B, T]  probabilities in (0, 1)
            # Clamp with float32-safe epsilon (1 - 1e-7 rounds to 1.0 in float32)
            p = probs.clamp(1e-4, 1.0 - 1e-4)

            mask = targets >= 0.0                      # exclude padding
            # Manual BCE: avoids the CUDA range assertion in nn.BCELoss
            t = targets[mask]; pm = p[mask]
            loss_per_step = -(t * torch.log(pm) + (1.0 - t) * torch.log(1.0 - pm))
            loss = loss_per_step.mean()

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            epoch_loss  += loss_per_step.sum().item()
            epoch_steps += mask.sum().item()

        train_loss = epoch_loss / max(epoch_steps, 1)
        val_loss, val_global_auc, val_macro_auc = _evaluate(model, val_loader, device)
        val_auc = val_global_auc if args.val_metric == "global" else val_macro_auc

        logger.info(
            "Epoch %3d/%d  train_loss=%.4f  val_loss=%.4f"
            "  val_AUC_global=%.4f  val_AUC_macro=%.4f%s",
            epoch, args.epochs,
            train_loss, val_loss, val_global_auc, val_macro_auc,
            "  ← best" if val_auc > best_val_auc else "",
        )

        history.append({
            "epoch":          epoch,
            "train_loss":     train_loss,
            "val_loss":       val_loss,
            "val_auc_global": val_global_auc,
            "val_auc_macro":  val_macro_auc,
        })

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch   = epoch
            # Stringify Path values so the checkpoint loads on any OS.
            _args_serialisable = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
            torch.save(
                {
                    "epoch":     epoch,
                    "model":     model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_auc":   val_auc,
                    "val_loss":  val_loss,
                    "dataset":   args.dataset,
                    "args":      _args_serialisable,
                    "meta": checkpoint_metadata(
                        args.dataset,
                        num_questions=num_questions,
                        num_kcs=num_kcs,
                        num_combos=num_combos,
                        attr_dim=attr_dim,
                        question_types=meta["question_types"],
                        time_interval_encoding=meta["time_interval_encoding"],
                    ),
                },
                args.checkpoint,
            )

    logger.info(
        "Training complete. Best val AUC=%.4f (%s) at epoch %d.",
        best_val_auc, args.val_metric, best_epoch,
    )

    # ── Test evaluation using best checkpoint ────────────────────────────────
    logger.info("Loading best checkpoint from %s …", args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])

    test_loss, test_global_auc, test_macro_auc = _evaluate(model, test_loader, device)
    logger.info(
        "Test  loss=%.4f  AUC_global=%.4f  AUC_macro=%.4f",
        test_loss, test_global_auc, test_macro_auc,
    )

    # ── Save run artifacts ───────────────────────────────────────────────────
    with open(args.output_dir / "training_history.pkl", "wb") as fh:
        pickle.dump(history, fh)

    test_metrics = {
        "dataset":         args.dataset,
        "test_loss":       test_loss,
        "test_auc_global": test_global_auc,
        "test_auc_macro":  test_macro_auc,
        "best_epoch":      best_epoch,
        "best_val_auc":    best_val_auc,
        "val_metric":      args.val_metric,
    }
    with open(args.output_dir / "test_metrics.json", "w") as fh:
        json.dump(test_metrics, fh, indent=2)

    with open(args.output_dir / "config_snapshot.json", "w") as fh:
        json.dump(vars(args), fh, default=str, indent=2)

    logger.info(
        "Artifacts saved: training_history.pkl, test_metrics.json, "
        "config_snapshot.json → %s",
        args.output_dir,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train XKT on a supported processed dataset")
    p.add_argument(
        "--config", type=Path, default=None,
        help="Optional JSON config file with default values (e.g. configs/xkt.json). "
             "Any CLI flag overrides the JSON value.",
    )
    p.add_argument(
        "--dataset", choices=DATASET_CHOICES, default="assist2009",
        help="Dataset vocabulary to train on (default: assist2009).",
    )
    p.add_argument(
        "--processed-dir", type=Path, default=None,
        help="Override the dataset's processed-data directory.",
    )
    p.add_argument(
        "--pebg-path", type=Path, default=None,
        help="Override the dataset-local PEBG file.",
    )
    p.add_argument(
        "--output-dir", type=Path, default=None,
        help="Directory for all run artifacts (checkpoint, history, metrics). "
             "Defaults to outputs/xkt/<ISO-timestamp>/.",
    )
    p.add_argument(
        "--checkpoint", type=Path, default=None,
        help="Override checkpoint path. Defaults to <output-dir>/checkpoint.pt.",
    )
    p.add_argument(
        "--tag", type=str, default=None,
        help="Human-readable label for this run (e.g. 'baseline', 'ablation-1'). "
             "Used as the output folder name. Defaults to an ISO datetime stamp.",
    )
    p.add_argument("--epochs",        type=int,   default=EPOCHS)
    p.add_argument("--batch-size",    type=int,   default=BATCH_SIZE)
    p.add_argument("--lr",            type=float, default=LR)
    p.add_argument("--weight-decay",  type=float, default=WEIGHT_DECAY)
    p.add_argument("--grad-clip",     type=float, default=GRAD_CLIP)
    p.add_argument("--max-seq-len",   type=int,   default=MAX_SEQ_LEN)
    p.add_argument("--min-seq-len",   type=int,   default=MIN_SEQ_LEN)
    p.add_argument("--seed",          type=int,   default=SEED)
    p.add_argument("--c-theta",      type=float, default=1.0,
                   help="Scaling factor for student ability in RT prediction (default 1.0).")
    p.add_argument("--softmax-slp", action="store_true",
                   help="Whether to apply a softmax to the selective perception weights (default False).")
    p.add_argument("--normalise-slp", action="store_true",
                   help="Whether to normalise the SP-ATT scores ρ_t to have zero mean and unit variance before applying the exponential activation (default False). " \
                   "Mutually exclusive with --softmax-slp; normalisation is an alternative way to prevent overflow issues when using raw scores for ρ_t," \
                   "allowing for a wider range of raw scores without risking instability.")
    p.add_argument(
        "--val-metric",
        choices=["global", "macro"],
        default="global",
        help="AUC variant used for val-based early stopping and checkpoint selection. "
             "'global' pools all predictions (micro); 'macro' averages per-student AUC.",
    )
    return load_config(p)


if __name__ == "__main__":
    train(_parse_args())
