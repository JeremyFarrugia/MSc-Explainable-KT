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
OUTPUT_ROOT   = Path(__file__).parent.parent / "outputs" / "exkt"

# Paper Section V-A hyper-parameters
EMBED_DIM  = 64
STATE_DIM  = 128
D_K        = 64
N_HEADS    = 4
D_C        = 64
D_A        = 128
KMP_WINDOW = 18

# Training defaults
EPOCHS      = 40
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
    total_loss   = 0.0
    total_steps  = 0
    rt_mse_sum   = 0.0
    rt_mse_steps = 0

    for batch in loader:
        q_ids     = batch["q_ids"].to(device)
        responses = batch["responses"].to(device)
        concepts  = batch["concept_dists"].to(device)
        co_idx    = batch["co_indices"].to(device)
        t_intvl   = batch["time_intervals"].to(device)
        attrs     = batch["attrs"].to(device)
        targets   = batch["targets"].to(device)
        rt_seq    = batch["rt_seq"].to(device)

        probs, rt_preds = model(q_ids, responses, concepts, co_idx, t_intvl, attrs, rt_seq=rt_seq)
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

        # RT MSE accumulation (non-missing only)
        rt_mask = mask & (rt_seq.abs() > 1e-6)
        if rt_mask.sum() > 0:
            rt_mse_sum   += (rt_preds[rt_mask] - rt_seq[rt_mask]).pow(2).sum().item()
            rt_mse_steps += rt_mask.sum().item()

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
    val_rt_mse = rt_mse_sum / max(rt_mse_steps, 1)

    model.train()
    return avg_loss, global_auc, macro_auc, val_rt_mse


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
        use_engagement=args.use_engagement,
        use_aux_time=args.use_aux_time,
        use_rt_in_amp=args.use_rt_in_amp,
        eng_hidden_dim=args.eng_hidden_dim,
        c_theta=args.c_theta,
        use_dina=args.use_dina,
        use_item_disc=args.use_item_disc,
        guess_ceiling=args.guess_ceiling,
        rpe_gradient_policy=args.rpe_gradient_policy,
        forgetting_mode=args.forgetting_mode,
        forgetting_gradient_policy=args.forgetting_gradient_policy,
        tanh_difficulty=args.tanh_difficulty,
        kc_attention_mode=args.kc_attention_mode,
        kc_recency_mode=args.kc_recency_mode,
    ).to(device)

    if args.lambda_difficulty_mean < 0.0:
        raise ValueError("lambda_difficulty_mean must be >= 0.")
    if args.lambda_difficulty_mean > 0.0 and not args.tanh_difficulty:
        raise ValueError(
            "lambda_difficulty_mean requires --tanh-difficulty because zero "
            "is outside sigmoid difficulty's usable range."
        )
    if args.lambda_kc_alignment < 0.0:
        raise ValueError("lambda_kc_alignment must be >= 0.")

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
            rt_seq    = batch["rt_seq"].to(device)

            optimizer.zero_grad()

            if (
                args.lambda_item_disc_mean > 0.0
                or args.lambda_difficulty_mean > 0.0
                or args.kc_attention_mode == "soft"
            ):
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
            p = probs.clamp(1e-4, 1.0 - 1e-4)

            mask = targets >= 0.0                      # exclude padding
            t = targets[mask]; pm = p[mask]
            loss_correct = -(t * torch.log(pm) + (1.0 - t) * torch.log(1.0 - pm))

            # Auxiliary RT loss (non-missing only)
            if args.use_aux_time:
                rt_mask = mask & (rt_seq.abs() > 1e-6)
                if rt_mask.sum() > 0:
                    loss_time = (rt_preds[rt_mask] - rt_seq[rt_mask]).pow(2).mean()
                else:
                    loss_time = rt_preds.new_tensor(0.0)
            else:
                loss_time = rt_preds.new_tensor(0.0)

            if args.lambda_item_disc_mean > 0.0 and "item_disc" in diagnostics:
                item_disc_mean = diagnostics["item_disc"][mask].mean()
                loss_item_disc = (item_disc_mean - 1.0).pow(2)
            else:
                loss_item_disc = rt_preds.new_tensor(0.0)

            if args.lambda_difficulty_mean > 0.0 and "difficulty" in diagnostics:
                loss_difficulty_mean = diagnostics["difficulty"][mask].mean().pow(2)
            else:
                loss_difficulty_mean = rt_preds.new_tensor(0.0)

            if "expert_tag_count" in diagnostics:
                kc_mask = mask & (diagnostics["expert_tag_count"] > 0)
                if kc_mask.any():
                    loss_kc_alignment = diagnostics["kc_alignment_loss"][kc_mask].mean()
                else:
                    loss_kc_alignment = rt_preds.new_tensor(0.0)
            else:
                loss_kc_alignment = rt_preds.new_tensor(0.0)

            loss = (
                loss_correct.mean()
                + args.lambda_rt * loss_time
                + args.lambda_item_disc_mean * loss_item_disc
                + args.lambda_difficulty_mean * loss_difficulty_mean
                + args.lambda_kc_alignment * loss_kc_alignment
            )

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            epoch_loss  += loss_correct.sum().item()
            epoch_steps += mask.sum().item()

        train_loss = epoch_loss / max(epoch_steps, 1)
        val_loss, val_global_auc, val_macro_auc, val_rt_mse = _evaluate(model, val_loader, device)
        val_auc = val_global_auc if args.val_metric == "global" else val_macro_auc

        logger.info(
            "Epoch %3d/%d  train_loss=%.4f  val_loss=%.4f"
            "  val_AUC_global=%.4f  val_AUC_macro=%.4f  val_RT_MSE=%.4f%s",
            epoch, args.epochs,
            train_loss, val_loss, val_global_auc, val_macro_auc, val_rt_mse,
            "  ← best" if val_auc > best_val_auc else "",
        )

        history.append({
            "epoch":          epoch,
            "train_loss":     train_loss,
            "val_loss":       val_loss,
            "val_auc_global": val_global_auc,
            "val_auc_macro":  val_macro_auc,
            "val_rt_mse":     val_rt_mse,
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

    test_loss, test_global_auc, test_macro_auc, test_rt_mse = _evaluate(model, test_loader, device)
    logger.info(
        "Test  loss=%.4f  AUC_global=%.4f  AUC_macro=%.4f  RT_MSE=%.4f",
        test_loss, test_global_auc, test_macro_auc, test_rt_mse,
    )

    # ── Save run artifacts ───────────────────────────────────────────────────
    with open(args.output_dir / "training_history.pkl", "wb") as fh:
        pickle.dump(history, fh)

    test_metrics = {
        "dataset":         args.dataset,
        "test_loss":       test_loss,
        "test_auc_global": test_global_auc,
        "test_auc_macro":  test_macro_auc,
        "test_rt_mse":     test_rt_mse,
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
    p = argparse.ArgumentParser(description="Train e-XKT on a supported processed dataset")
    p.add_argument(
        "--config", type=Path, default=None,
        help="Optional JSON config file with default values (e.g. configs/exkt.json). "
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
             "Defaults to outputs/exkt/<ISO-timestamp>/.",
    )
    p.add_argument(
        "--checkpoint", type=Path, default=None,
        help="Override checkpoint path. Defaults to <output-dir>/checkpoint.pt.",
    )
    p.add_argument(
        "--tag", type=str, default=None,
        help="Human-readable label for this run (e.g. 'baseline', 'no-engagement'). "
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
    # e-XKT extension flags
    p.add_argument("--use-engagement",    dest="use_engagement",  action="store_true",  default=True)
    p.add_argument("--no-engagement",     dest="use_engagement",  action="store_false")
    p.add_argument("--use-dina",          dest="use_dina",    action="store_true",  default=True)
    p.add_argument("--no-dina",           dest="use_dina",    action="store_false")
    p.add_argument("--use-item-disc",     dest="use_item_disc", action="store_true", default=True)
    p.add_argument("--no-item-disc",      dest="use_item_disc", action="store_false")
    p.add_argument(
        "--guess-ceiling",
        type=float,
        default=0.15,
        help="Upper bound for item-level guessing (historical default: 0.15).",
    )
    p.add_argument(
        "--rpe-gradient-policy",
        choices=["detached", "correctness"],
        default="detached",
        help=(
            "Use historical ART-only GRU training ('detached') or allow the "
            "correctness loss through slip/internalisation heads ('correctness')."
        ),
    )
    p.add_argument(
        "--forgetting-mode",
        choices=["global", "rpe"],
        default="global",
        help=(
            "Use KMP's learned global gamma ('global') or an RPE-conditioned "
            "per-step forgetting gate ('rpe')."
        ),
    )
    p.add_argument(
        "--forgetting-gradient-policy",
        choices=["detached", "correctness"],
        default="detached",
        help=(
            "Stop correctness gradients from the forgetting gate before the "
            "RPE state ('detached') or restore that route ('correctness')."
        ),
    )
    p.add_argument("--use-aux-time",      dest="use_aux_time",    action="store_true",  default=True)
    p.add_argument("--no-aux-time",       dest="use_aux_time",    action="store_false")
    p.add_argument("--use-rt-in-amp",     dest="use_rt_in_amp",   action="store_true",  default=True)
    p.add_argument("--no-rt-in-amp",      dest="use_rt_in_amp",   action="store_false")
    p.add_argument("--tanh-difficulty",  dest="tanh_difficulty", action="store_true",  default=False,
                   help="Use tanh activation for difficulty FFN (default False).")
    p.add_argument("--lambda-rt",     type=float, default=0.5,
                   help="Weight of the auxiliary RT MSE loss (default 0.5).")
    p.add_argument("--lambda-item-disc-mean", type=float, default=0.0,
                   help="Weight for regularising mean item discrimination a_i toward 1.0 (default 0.0).")
    p.add_argument("--lambda-difficulty-mean", type=float, default=0.0,
                   help="Weight for regularising mean tanh difficulty toward 0.0 (default 0.0).")
    p.add_argument(
        "--kc-attention-mode",
        choices=["hard", "soft"],
        default="hard",
        help="Use the original expert-tag mask or unrestricted soft KC routing.",
    )
    p.add_argument(
        "--kc-recency-mode",
        choices=["expert", "inferred"],
        default="expert",
        help="Build KMP recency from expert tags or live inferred KC attention.",
    )
    p.add_argument(
        "--lambda-kc-alignment",
        type=float,
        default=0.0,
        help="Weight for the tag-set negative-log attention mass loss.",
    )
    p.add_argument("--eng-hidden-dim", type=int,  default=64,
                   help="Engagement hidden state dimension d_e (default 64).")
    p.add_argument(
        "--val-metric",
        choices=["global", "macro"],
        default="global",
        help="AUC variant used for val-based early stopping and checkpoint selection. "
             "'global' pools all predictions (micro); 'macro' averages per-student AUC.",
    )
    p.add_argument("--c-theta",      type=float, default=1.0,
                   help="Scaling factor for student ability in RT prediction (default 1.0).")
    return load_config(p)


if __name__ == "__main__":
    train(_parse_args())
