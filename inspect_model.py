"""
Model Inspection Script
=======================
Runs a fully instrumented forward pass over the test set and saves per-student,
per-timestep intermediate values for analysis.

Usage (from repository root):
    python inspect_model.py --model e-xkt
    python inspect_model.py --model xkt
    python inspect_model.py --model e-xkt --max-students 50   # quick subset

Output:
    e-xkt_analysis.pkl   or   xkt_analysis.pkl

The pickle is a list of dicts, one per test student:
    student_idx   : int        — index into the test split
    seq_len       : int        — number of real (non-padding) timesteps
    q_ids         : [T]        — question IDs
    actual_response : [T]      — binary correctness r_t ∈ {0,1}
    pred_response   : [T]      — predicted probability p_t ∈ (0,1)
    ability         : [T]      — α^Tθ scalar before engagement modulation
    difficulty      : [T]      — item difficulty d_t ∈ (0,1)
    mastery         : [T, N]   — θ_t per-concept mastery ∈ (-1,1)
    alpha           : [T, N]   — α_t per-concept discrimination
    item_disc       : [T]      — item discrimination/slope a_i
    # e-xkt only:
    engagement      : [T]      — ε_t ∈ (0,1)
    pred_rt         : [T]      — predicted normalised RT ∈ (-1,1)
    actual_rt       : [T]      — actual normalised RT (0.0 = missing)
"""

from __future__ import annotations

import argparse
import importlib
import logging
import pathlib
import pickle
import sys
from pathlib import Path
from typing import Optional
from helper import ROOT, OUTPUTS_ROOT, _resolve_run_dir, resolve_checkpoint_dataset_paths
from dataset_support import DATASET_CHOICES, validate_data_metadata

# Checkpoints saved on Windows embed WindowsPath objects; patch so they
# unpickle cleanly on Linux (the patch is harmless on Windows).
if not hasattr(pathlib, "WindowsPath"):
    pathlib.WindowsPath = pathlib.PurePosixPath  # type: ignore[attr-defined]

import numpy as np
import torch
import torch.nn.functional as F

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Shared hyper-parameters (match train.py for both models)
EMBED_DIM  = 64
STATE_DIM  = 128
D_K        = 64
N_HEADS    = 4
D_C        = 64
D_A        = 128
KMP_WINDOW = 18

# ---------------------------------------------------------------------------
# Instrumented forward passes
# ---------------------------------------------------------------------------

@torch.no_grad()
def _exkt_explain_forward(model, batch, device) -> list[dict]:
    """
    Mirror the e-xkt forward loop, collecting all intermediate values.
    Returns a list of per-student dicts (one per sample in the batch).
    """
    q_ids_b      = batch["q_ids"].to(device)          # [B, T]
    responses_b  = batch["responses"].to(device)       # [B, T]
    concepts_b   = batch["concept_dists"].to(device)  # [B, T, N]
    co_idx_b     = batch["co_indices"].to(device)     # [B, T]
    t_intvl_b    = batch["time_intervals"].to(device) # [B, T]
    attrs_b      = batch["attrs"].to(device)           # [B, T, attr_dim]
    targets_b    = batch["targets"].to(device)         # [B, T]
    rt_seq_b     = batch["rt_seq"].to(device)          # [B, T]

    B, seq_len = q_ids_b.shape

    amp_hidden_dim = model.amp.hidden_dim
    v_prev    = torch.zeros(B, amp_hidden_dim, device=device)
    a_prev    = torch.zeros(B, amp_hidden_dim, device=device)
    M_t       = model.M_c.unsqueeze(0).expand(B, -1, -1).clone()
    concept_window = torch.zeros(B, model.kmp_window, model.num_concepts, device=device)
    inferred_recency_history: list[torch.Tensor] = []

    eng_h_prev = torch.zeros(B, model.eng_hidden_dim, device=device) if model.use_engagement else None
    rt_prev    = torch.zeros(B, 1, device=device)
    r_prev     = torch.zeros(B, 1, device=device)
    qa_prev    = torch.zeros(B, model.d_a, device=device)
    q_prev     = torch.zeros(B, model.d_q, device=device)

    # Per-step accumulators: lists of [B] or [B, N] tensors
    acc: dict[str, list] = {
        "q_ids":            [],
        "actual_response":  [],
        "pred_response":    [],
        "ability":          [],
        "difficulty":       [],
        "item_disc":        [],
        "mastery":          [],      # [B, N] masked θ_t (zero for non-annotated KCs)
        "mastery_raw":      [],      # [B, N] unmasked a_t (all KCs, from M^c directly)
        "alpha":            [],      # [B, N] per step
        "sigma_mirt":       [],      # [B] IRT mastery prob before DINA correction
        "g_guess":          [],      # [B] DINA guess probability (item-level from q_t)
        "g_slip":           [],      # [B] DINA slip probability (session-level from h_e)
        "g_intern":         [],      # [B] KMP internalisation gate
        "g_forget":         [],      # [B] KMP forgetting gate
        "forget_coefficient": [],    # [B] actually applied gamma or RPE gate
        "internalise_update_norm": [],
        "forget_update_norm": [],
        "forget_update_ratio": [],
        "memory_norm_pre_update": [],
        "previous_response": [],
        "previous_rt":      [],
        "has_previous_interaction": [],
        "p_guess_correct":  [],      # [B] P(guessed | correct) = g_guess*(1-σ)/p_t
        "p_knew_correct":   [],      # [B] P(knew   | correct) = (1-g_slip)*σ/p_t
        "p_slip_incorrect": [],      # [B] P(slipped| incorrect) = g_slip*σ/(1-p_t)
        "pred_rt":          [],
        "actual_rt":        [],
        "kc_tag_mass":      [],
        "kc_off_tag_mass":  [],
        "kc_alignment_loss": [],
        "expert_tag_count": [],
    }

    for t in range(seq_len):
        previous_response_t = r_prev.squeeze(-1)
        previous_rt_t = rt_prev.squeeze(-1)
        has_previous_t = torch.full(
            (B,), t > 0, dtype=torch.bool, device=device
        )
        # Step 1: Engagement
        if model.use_engagement:
            h_e_t, g_slip_t, g_intern_t, g_forget_t = model.engagement(
                rt_prev, r_prev, qa_prev, q_prev, eng_h_prev
            )
            eng_h_prev = h_e_t
        else:
            h_e_t = g_slip_t = g_intern_t = g_forget_t = None
            h_e_t = torch.zeros(B, model.eng_hidden_dim, device=device)  # [B, d_e], still needed as input to time predictor when use_aux_time=True, but the predictor ignores it internally

        # Step 2: MFE
        e_t = attrs_b[:, t] if attrs_b is not None else None
        q_t, q_tilde, q_hat, qa_t = model.mfe(
            q_id=q_ids_b[:, t],
            co_idx=co_idx_b[:, t],
            response=responses_b[:, t],
            e_t=e_t,
        )

        # Step 3: Selective Perception
        beta_t, rho_t = model.selective_perception(q_t, M_t, concepts_b[:, t])
        concept_mask_t = concepts_b[:, t].float()
        expert_tag_count_t = concept_mask_t.sum(dim=1)
        kc_tag_mass_t = (
            beta_t.squeeze(-1) * concept_mask_t
        ).sum(dim=1)
        kc_alignment_loss_t = torch.where(
            expert_tag_count_t > 0,
            -torch.log(kc_tag_mass_t.clamp_min(1e-8)),
            torch.zeros_like(kc_tag_mass_t),
        )

        # Step 4: MIRT — replicate internals to collect intermediates
        mirt = model.mirt
        inner = F.gelu(mirt.retrieval_inner(M_t))            # [B, N, d_m]
        a_t_raw = torch.tanh(mirt.retrieval_outer(inner))    # [B, N, 1] unmasked mastery
        theta_t = (
            a_t_raw * concepts_b[:, t].unsqueeze(-1)
            if getattr(model, "kc_attention_mode", "hard") == "hard"
            else a_t_raw
        )
        alpha_t  = beta_t                                     # [B, N, 1]

        rho_flat = rho_t.squeeze(-1)                          # [B, N]
        if mirt.attr_dim > 0 and e_t is not None:
            D_t = torch.cat([e_t, q_hat, q_t, rho_flat], dim=-1)
        else:
            D_t = torch.cat([q_hat, q_t, rho_flat], dim=-1)
        d_t = mirt.difficulty_ffn(D_t)                       # [B, 1]

        if getattr(mirt, "use_item_disc", False):
            if mirt.attr_dim > 0 and e_t is not None:
                A_t = torch.cat([e_t, q_hat, q_t], dim=-1)
            else:
                A_t = torch.cat([q_hat, q_t], dim=-1)
            disc_raw = mirt.discrimination_ffn(A_t)
            item_disc = mirt.item_disc_min + (
                mirt.item_disc_max - mirt.item_disc_min
            ) * torch.sigmoid(disc_raw)                       # [B, 1]
        else:
            item_disc = torch.ones_like(d_t)                  # [B, 1]

        ability_flat = (alpha_t * theta_t).sum(dim=1)        # [B, 1]  raw α^Tθ

        sigma_mirt = torch.sigmoid(mirt.c_theta * item_disc * (ability_flat - d_t))  # [B, 1]

        # Match MIRTPredictor.forward exactly:
        #   if DINA is enabled, use item-level guess and either engagement slip
        #   or the scalar fallback slip; otherwise pure MIRT.
        if mirt.use_dina:
            g_guess_t = mirt.guess_ceiling * torch.sigmoid(
                mirt.guess_head(q_t)
            ).squeeze(-1)  # [B]
            if g_slip_t is None:
                g_slip_t = mirt.learnable_slip.clamp(0, 0.10).expand(B)         # [B]
            else:
                g_slip_t = g_slip_t.clamp(0, 0.10)                              # [B]

            g_g = g_guess_t.unsqueeze(-1)
            g_s = g_slip_t.unsqueeze(-1)
            p_t = ((1.0 - g_s) * sigma_mirt + g_g * (1.0 - sigma_mirt)).squeeze(-1)
        else:
            g_guess_t = torch.zeros(B, device=device)
            g_slip_t  = torch.zeros(B, device=device)
            p_t = sigma_mirt.squeeze(-1)

        # Bayesian posterior attributions
        eps_safe = 1e-7
        sigma_flat = sigma_mirt.squeeze(-1)                  # [B]
        p_t_safe   = p_t.clamp(eps_safe, 1.0 - eps_safe)    # [B]
        # P(guessed | correct): fraction of p_t explained by guessing
        p_guess_correct  = (g_guess_t * (1.0 - sigma_flat) / p_t_safe).clamp(0.0, 1.0)
        # P(knew    | correct): fraction of p_t explained by genuine knowledge
        p_knew_correct   = ((1.0 - g_slip_t) * sigma_flat / p_t_safe).clamp(0.0, 1.0)
        # P(slipped | incorrect): fraction of (1-p_t) explained by slipping
        p_slip_incorrect = (g_slip_t * sigma_flat / (1.0 - p_t_safe)).clamp(0.0, 1.0)

        # Step 5: RT prediction
        if model.use_aux_time:
            rt_hat_t = model.time_predictor(
                ability_flat=ability_flat,
                q_hat=q_hat,
                rho_flat=rho_flat,
                h_e=h_e_t,
            )
        else:
            rt_hat_t = torch.zeros_like(p_t)

        # Step 6: AMP (no engagement)
        rt_t_in = rt_seq_b[:, t].unsqueeze(-1) if rt_seq_b is not None else None
        iota_w_t, v_prev, a_prev = model.amp(
            q_t=q_t, qa_t=qa_t, q_hat=q_hat, rho_t=rho_t,
            v_prev=v_prev, a_prev=a_prev, rt_t=rt_t_in,
        )

        # Step 7: d_t window update
        if getattr(model, "kc_recency_mode", "expert") == "expert":
            slot = t % model.kmp_window
            concept_window[:, slot, :] = concept_mask_t
            d_freq = concept_window.sum(dim=1, keepdim=False).unsqueeze(-1)
        else:
            recency_t = beta_t * expert_tag_count_t.view(B, 1, 1)
            inferred_recency_history.append(recency_t)
            if len(inferred_recency_history) > model.kmp_window:
                inferred_recency_history.pop(0)
            d_freq = torch.stack(inferred_recency_history, dim=0).sum(dim=0)

        # Step 8: KMP
        M_t, kmp_diagnostics = model.kmp(
            M_prev=M_t, iota_w_t=iota_w_t, beta_t=beta_t,
            rho_t=rho_t, d_t=d_freq, g_intern=g_intern_t, g_forget=g_forget_t,
            return_diagnostics=True,
        )

        # Step 9: update previous-step state for engagement
        if model.use_engagement:
            rt_prev = rt_seq_b[:, t].unsqueeze(-1) if rt_seq_b is not None else torch.zeros(B, 1, device=device)
            r_prev  = responses_b[:, t].unsqueeze(-1).float()
            qa_prev = qa_t
            q_prev  = q_t

        # Accumulate
        acc["q_ids"].append(q_ids_b[:, t])               # [B]
        acc["actual_response"].append(responses_b[:, t]) # [B]
        acc["pred_response"].append(p_t)                  # [B]
        acc["ability"].append(ability_flat.squeeze(-1))   # [B]
        #acc["ability"].append(theta_t.sum(dim=1).squeeze(-1))  # raw mastery sum, without discrimination weighting
        acc["difficulty"].append(d_t.squeeze(-1))         # [B]
        acc["item_disc"].append(item_disc.squeeze(-1))     # [B]
        acc["mastery"].append(theta_t.squeeze(-1))        # [B, N] masked
        acc["mastery_raw"].append(a_t_raw.squeeze(-1))    # [B, N] unmasked
        acc["alpha"].append(alpha_t.squeeze(-1))          # [B, N]
        acc["sigma_mirt"].append(sigma_flat)              # [B]
        _zero = torch.zeros(B, device=device)
        acc["g_guess"].append(g_guess_t)
        acc["g_slip"].append(g_slip_t   if g_slip_t  is not None else _zero)
        acc["g_intern"].append(g_intern_t if g_intern_t is not None else _zero)
        acc["g_forget"].append(g_forget_t if g_forget_t is not None else _zero)
        acc["forget_coefficient"].append(kmp_diagnostics["forget_coefficient"])
        acc["internalise_update_norm"].append(
            kmp_diagnostics["internalise_update_norm"]
        )
        acc["forget_update_norm"].append(kmp_diagnostics["forget_update_norm"])
        acc["forget_update_ratio"].append(kmp_diagnostics["forget_update_ratio"])
        acc["memory_norm_pre_update"].append(
            kmp_diagnostics["memory_norm_pre_update"]
        )
        acc["previous_response"].append(previous_response_t)
        acc["previous_rt"].append(previous_rt_t)
        acc["has_previous_interaction"].append(has_previous_t)
        acc["p_guess_correct"].append(p_guess_correct)    # [B]
        acc["p_knew_correct"].append(p_knew_correct)      # [B]
        acc["p_slip_incorrect"].append(p_slip_incorrect)  # [B]
        acc["pred_rt"].append(rt_hat_t)                   # [B]
        acc["actual_rt"].append(rt_seq_b[:, t])           # [B]
        acc["kc_tag_mass"].append(kc_tag_mass_t)
        acc["kc_off_tag_mass"].append((1.0 - kc_tag_mass_t).clamp(0.0, 1.0))
        acc["kc_alignment_loss"].append(kc_alignment_loss_t)
        acc["expert_tag_count"].append(expert_tag_count_t)

    # Stack: each key → [T, B] or [T, B, N], then transpose to [B, T, ...]
    stacked = {k: torch.stack(v, dim=0) for k, v in acc.items()}

    results = []
    for b in range(B):
        mask = (targets_b[b] >= 0.0)   # [T] real steps
        T_real = mask.sum().item()
        if T_real == 0:
            continue
        rec = {
            "seq_len":         T_real,
            "q_ids":           stacked["q_ids"][:, b][mask].cpu().numpy().astype(int),
            "actual_response": stacked["actual_response"][:, b][mask].cpu().numpy(),
            "pred_response":   stacked["pred_response"][:, b][mask].cpu().numpy(),
            "ability":         stacked["ability"][:, b][mask].cpu().numpy(),
            "difficulty":      stacked["difficulty"][:, b][mask].cpu().numpy(),
            "item_disc":       stacked["item_disc"][:, b][mask].cpu().numpy(),
            "mastery":         stacked["mastery"][:, b, :][mask].cpu().numpy(),      # [T, N] masked
            "mastery_raw":     stacked["mastery_raw"][:, b, :][mask].cpu().numpy(),  # [T, N] unmasked
            "alpha":           stacked["alpha"][:, b, :][mask].cpu().numpy(),        # [T, N]
            # engagement signals (zeros when use_engagement=False)
            "engagement":      stacked["g_intern"][:, b][mask].cpu().numpy(),  # backward compat alias
            "sigma_mirt":      stacked["sigma_mirt"][:, b][mask].cpu().numpy(),
            "g_guess":         stacked["g_guess"][:, b][mask].cpu().numpy(),
            "g_slip":          stacked["g_slip"][:, b][mask].cpu().numpy(),
            "g_intern":        stacked["g_intern"][:, b][mask].cpu().numpy(),
            "g_forget":        stacked["g_forget"][:, b][mask].cpu().numpy(),
            "forget_coefficient": stacked["forget_coefficient"][:, b][mask].cpu().numpy(),
            "internalise_update_norm": stacked["internalise_update_norm"][:, b][mask].cpu().numpy(),
            "forget_update_norm": stacked["forget_update_norm"][:, b][mask].cpu().numpy(),
            "forget_update_ratio": stacked["forget_update_ratio"][:, b][mask].cpu().numpy(),
            "memory_norm_pre_update": stacked["memory_norm_pre_update"][:, b][mask].cpu().numpy(),
            "previous_response": stacked["previous_response"][:, b][mask].cpu().numpy(),
            "previous_rt": stacked["previous_rt"][:, b][mask].cpu().numpy(),
            "has_previous_interaction": stacked["has_previous_interaction"][:, b][mask].cpu().numpy(),
            "p_guess_correct": stacked["p_guess_correct"][:, b][mask].cpu().numpy(),
            "p_knew_correct":  stacked["p_knew_correct"][:, b][mask].cpu().numpy(),
            "p_slip_incorrect":stacked["p_slip_incorrect"][:, b][mask].cpu().numpy(),
            "pred_rt":         stacked["pred_rt"][:, b][mask].cpu().numpy(),
            "actual_rt":       stacked["actual_rt"][:, b][mask].cpu().numpy(),
            "kc_tag_mass":     stacked["kc_tag_mass"][:, b][mask].cpu().numpy(),
            "kc_off_tag_mass": stacked["kc_off_tag_mass"][:, b][mask].cpu().numpy(),
            "kc_alignment_loss": stacked["kc_alignment_loss"][:, b][mask].cpu().numpy(),
            "expert_tag_count": stacked["expert_tag_count"][:, b][mask].cpu().numpy(),
            "kc_attention_mode": getattr(model, "kc_attention_mode", "hard"),
            "kc_recency_mode": getattr(model, "kc_recency_mode", "expert"),
            "forgetting_mode": getattr(model, "forgetting_mode", "global"),
            "rpe_gradient_policy": getattr(model, "rpe_gradient_policy", "detached"),
            "forgetting_gradient_policy": getattr(
                model, "forgetting_gradient_policy", "detached"
            ),
        }
        results.append(rec)
    return results


@torch.no_grad()
def _xkt_explain_forward(model, batch, device) -> list[dict]:
    """
    Mirror the xkt forward loop, collecting all intermediate values.
    Returns a list of per-student dicts (one per sample in the batch).
    """
    q_ids_b      = batch["q_ids"].to(device)
    responses_b  = batch["responses"].to(device)
    concepts_b   = batch["concept_dists"].to(device)
    co_idx_b     = batch["co_indices"].to(device)
    t_intvl_b    = batch["time_intervals"].to(device)
    attrs_b      = batch["attrs"].to(device)
    targets_b    = batch["targets"].to(device)

    B, seq_len = q_ids_b.shape

    amp_hidden_dim = model.amp.hidden_dim
    v_prev = torch.zeros(B, amp_hidden_dim, device=device)
    a_prev = torch.zeros(B, amp_hidden_dim, device=device)
    M_t    = model.M_c.unsqueeze(0).expand(B, -1, -1).clone()
    concept_window = torch.zeros(B, model.kmp_window, model.num_concepts, device=device)

    acc: dict[str, list] = {
        "q_ids":            [],
        "actual_response":  [],
        "pred_response":    [],
        "ability":          [],
        "difficulty":       [],
        "mastery":          [],      # [B, N] masked θ_t
        "mastery_raw":      [],      # [B, N] unmasked a_t
        "alpha":            [],
    }

    for t in range(seq_len):
        e_t = attrs_b[:, t] if attrs_b is not None else None
        q_t, q_tilde, q_hat, qa_t = model.mfe(
            q_id=q_ids_b[:, t],
            co_idx=co_idx_b[:, t],
            response=responses_b[:, t],
            e_t=e_t,
        )

        beta_t, rho_t = model.selective_perception(q_t, M_t, concepts_b[:, t])

        # Replicate MIRT internals to expose intermediates
        mirt = model.mirt
        inner   = F.gelu(mirt.retrieval_inner(M_t))
        a_t_raw = torch.tanh(mirt.retrieval_outer(inner))    # [B, N, 1] unmasked mastery
        theta_t = a_t_raw * concepts_b[:, t].unsqueeze(-1)   # [B, N, 1] masked to annotated KCs
        alpha_t = beta_t                                      # [B, N, 1]

        rho_flat = rho_t.squeeze(-1)
        if mirt.attr_dim > 0 and e_t is not None:
            D_t = torch.cat([e_t, q_hat, q_t, rho_flat], dim=-1)
        else:
            D_t = torch.cat([q_hat, q_t, rho_flat], dim=-1)
        d_t = mirt.difficulty_ffn(D_t)                       # [B, 1]

        ability_flat = (alpha_t * theta_t).sum(dim=1)        # [B, 1]
        p_t = torch.sigmoid(mirt.c_theta * (ability_flat - d_t)).squeeze(-1)  # [B]

        iota_w_t, v_prev, a_prev = model.amp(
            q_t=q_t, qa_t=qa_t, q_hat=q_hat, rho_t=rho_t,
            v_prev=v_prev, a_prev=a_prev,
        )

        slot = t % model.kmp_window
        concept_window[:, slot, :] = concepts_b[:, t].float()
        d_freq = concept_window.sum(dim=1, keepdim=False).unsqueeze(-1)

        M_t = model.kmp(
            M_prev=M_t, iota_w_t=iota_w_t, beta_t=beta_t,
            rho_t=rho_t, d_t=d_freq,
        )

        acc["q_ids"].append(q_ids_b[:, t])
        acc["actual_response"].append(responses_b[:, t])
        acc["pred_response"].append(p_t)
        acc["ability"].append(ability_flat.squeeze(-1))
        #acc["ability"].append(theta_t.sum(dim=1).squeeze(-1))  # raw mastery sum, without discrimination weighting
        acc["difficulty"].append(d_t.squeeze(-1))
        acc["mastery"].append(theta_t.squeeze(-1))
        acc["mastery_raw"].append(a_t_raw.squeeze(-1))
        acc["alpha"].append(alpha_t.squeeze(-1))

    stacked = {k: torch.stack(v, dim=0) for k, v in acc.items()}

    results = []
    for b in range(B):
        mask   = (targets_b[b] >= 0.0)
        T_real = mask.sum().item()
        if T_real == 0:
            continue
        rec = {
            "seq_len":         T_real,
            "q_ids":           stacked["q_ids"][:, b][mask].cpu().numpy().astype(int),
            "actual_response": stacked["actual_response"][:, b][mask].cpu().numpy(),
            "pred_response":   stacked["pred_response"][:, b][mask].cpu().numpy(),
            "ability":         stacked["ability"][:, b][mask].cpu().numpy(),
            "difficulty":      stacked["difficulty"][:, b][mask].cpu().numpy(),
            "mastery":         stacked["mastery"][:, b, :][mask].cpu().numpy(),      # [T, N] masked
            "mastery_raw":     stacked["mastery_raw"][:, b, :][mask].cpu().numpy(),  # [T, N] unmasked
            "alpha":           stacked["alpha"][:, b, :][mask].cpu().numpy(),        # [T, N]
        }
        results.append(rec)
    return results


# ---------------------------------------------------------------------------
# Model + data loading helpers
# ---------------------------------------------------------------------------

def _load_state_dict_compat(model, state_dict):
    """Load checkpoints while tolerating known scalar additions in MIRTPredictor."""
    allowed_missing = {"mirt.learnable_guess", "mirt.learnable_slip"}
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = set(incompatible.missing_keys)
    unexpected = set(incompatible.unexpected_keys)
    if missing - allowed_missing or unexpected:
        raise RuntimeError(
            "Checkpoint is incompatible with current model. "
            f"Missing={sorted(missing)} Unexpected={sorted(unexpected)}"
        )
    if missing:
        logger.warning(
            "Checkpoint missing known compatibility keys: %s",
            ", ".join(sorted(missing)),
        )


def _load_exkt(device, processed_dir, pebg_path, max_seq_len, min_seq_len, seed, ckpt_dir, dataset):
    source_dir = ROOT / "e-xkt"
    sys.path.insert(0, str(source_dir))
    from xkt import XKT
    from data import get_dataloaders
    sys.path.pop(0)

    _, _, test_loader, meta = get_dataloaders(
        processed_dir=processed_dir,
        pebg_path=None,
        dataset=dataset,
        max_seq_len=max_seq_len,
        min_seq_len=min_seq_len,
        batch_size=1,
        seed=seed,
    )

    ckpt = torch.load(ckpt_dir / "checkpoint.pt", map_location=device, weights_only=False)
    validate_data_metadata(ckpt, meta, str(ckpt_dir / "checkpoint.pt"))
    saved_args = ckpt.get("args", ckpt.get("config", {}))

    model = XKT(
        num_questions      = meta["num_questions"],
        num_concepts       = meta["num_kcs"],
        num_concept_combos = meta["num_combos"],
        embed_dim          = EMBED_DIM,
        state_dim          = STATE_DIM,
        d_k                = D_K,
        n_heads            = N_HEADS,
        d_c                = D_C,
        d_a                = D_A,
        attr_dim           = meta["attr_dim"],
        kmp_window         = KMP_WINDOW,
        use_engagement     = saved_args.get("use_engagement", True),
        use_dina           = saved_args.get("use_dina", True),
        use_aux_time       = saved_args.get("use_aux_time", True),
        use_rt_in_amp      = saved_args.get("use_rt_in_amp", True),
        eng_hidden_dim     = saved_args.get("eng_hidden_dim", 64),
        c_theta            = saved_args.get("c_theta", 1.0),
        use_item_disc      = saved_args.get("use_item_disc", False),
        guess_ceiling      = saved_args.get("guess_ceiling", 0.15),
        rpe_gradient_policy=saved_args.get("rpe_gradient_policy", "detached"),
        forgetting_mode    = saved_args.get("forgetting_mode", "global"),
        forgetting_gradient_policy=saved_args.get(
            "forgetting_gradient_policy", "detached"
        ),
        tanh_difficulty    = saved_args.get("tanh_difficulty", False),
        kc_attention_mode  = saved_args.get("kc_attention_mode", "hard"),
        kc_recency_mode    = saved_args.get("kc_recency_mode", "expert"),
    ).to(device)

    _load_state_dict_compat(model, ckpt["model"])
    model.eval()

    return model, test_loader, meta


def _load_xkt(device, processed_dir, pebg_path, max_seq_len, min_seq_len, seed, ckpt_dir, dataset):
    source_dir = ROOT / "xkt"
    sys.path.insert(0, str(source_dir))
    from xkt import XKT
    from data import get_dataloaders
    sys.path.pop(0)

    _, _, test_loader, meta = get_dataloaders(
        processed_dir=processed_dir,
        pebg_path=None,
        dataset=dataset,
        max_seq_len=max_seq_len,
        min_seq_len=min_seq_len,
        batch_size=1,
        seed=seed,
    )

    ckpt = torch.load(ckpt_dir / "checkpoint.pt", map_location=device, weights_only=False)
    validate_data_metadata(ckpt, meta, str(ckpt_dir / "checkpoint.pt"))
    saved_args = ckpt.get("args", ckpt.get("config", {}))

    model = XKT(
        num_questions      = meta["num_questions"],
        num_concepts       = meta["num_kcs"],
        num_concept_combos = meta["num_combos"],
        embed_dim          = EMBED_DIM,
        state_dim          = STATE_DIM,
        d_k                = D_K,
        n_heads            = N_HEADS,
        d_c                = D_C,
        d_a                = D_A,
        attr_dim           = meta["attr_dim"],
        kmp_window         = KMP_WINDOW,
        softmax_slp        = saved_args.get("softmax_slp", False),
        normalise_slp      = saved_args.get("normalise_slp", False),
        c_theta            = saved_args.get("c_theta", 1.0),
    ).to(device)

    _load_state_dict_compat(model, ckpt["model"])
    model.eval()

    return model, test_loader, meta


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Collect explainable intermediate values over the test set.")
    parser.add_argument("--model", choices=["xkt", "e-xkt"], required=True,
                        help="Which model to inspect.")

    # Run selection -- exactly one of --tag or --most-recent must be given
    run_group = parser.add_mutually_exclusive_group(required=True)
    run_group.add_argument(
        "--tag", type=str, default=None,
        help="Tag (folder name) of the training run to inspect, e.g. 'baseline'.",
    )
    run_group.add_argument(
        "--most-recent", action="store_true", default=False,
        help="Automatically select the most recently trained checkpoint for this model.",
    )

    parser.add_argument(
        "--dataset", choices=DATASET_CHOICES, default=None,
        help="Optional compatibility check; normally inferred from checkpoint metadata.",
    )
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--pebg-path", type=Path, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--min-seq-len", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-students", type=int, default=None,
                        help="Limit number of test students (for quick testing).")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    logger.info("Device: %s | Model: %s", device, args.model)

    # Resolve which run directory to use
    run_dir = _resolve_run_dir(args.model, args.tag, args.most_recent, args.dataset)
    logger.info("Checkpoint directory: %s", run_dir)
    dataset_paths, checkpoint = resolve_checkpoint_dataset_paths(
        run_dir, args.dataset, args.processed_dir, args.pebg_path
    )
    args.dataset = dataset_paths.dataset
    args.processed_dir = dataset_paths.processed_dir
    args.pebg_path = dataset_paths.pebg_path
    saved_args = checkpoint.get("args", checkpoint.get("config", {}))
    args.max_seq_len = (
        args.max_seq_len
        if args.max_seq_len is not None
        else int(saved_args.get("max_seq_len", 200))
    )
    args.min_seq_len = (
        args.min_seq_len
        if args.min_seq_len is not None
        else int(saved_args.get("min_seq_len", 10))
    )
    args.seed = args.seed if args.seed is not None else int(saved_args.get("seed", 42))
    logger.info("Dataset: %s | processed data: %s", args.dataset, args.processed_dir)

    if args.model == "e-xkt":
        model, test_loader, meta = _load_exkt(
            device, args.processed_dir, args.pebg_path,
            args.max_seq_len, args.min_seq_len, args.seed, run_dir,
            args.dataset,
        )
        explain_fn = _exkt_explain_forward
    else:
        model, test_loader, meta = _load_xkt(
            device, args.processed_dir, args.pebg_path,
            args.max_seq_len, args.min_seq_len, args.seed, run_dir,
            args.dataset,
        )
        explain_fn = _xkt_explain_forward

    num_kcs = meta["num_kcs"]
    logger.info("Test students: %d | N=%d", meta["n_test"], num_kcs)

    # Load concept names if available
    kcs_path = args.processed_dir / "kcs.csv"
    concept_names = None
    if kcs_path.exists():
        import pandas as pd
        kcs_df = pd.read_csv(kcs_path)
        # Expect columns: kc_id, kc_name (or similar)
        name_col = next((c for c in kcs_df.columns if "name" in c.lower()), None)
        id_col   = next((c for c in kcs_df.columns if "id" in c.lower()), "kc_id")
        if name_col:
            concept_names = dict(zip(kcs_df[id_col].astype(int), kcs_df[name_col].astype(str)))
            logger.info("Loaded %d concept names from kcs.csv", len(concept_names))

    all_records = []
    student_idx = 0
    rec_counts = {}

    for batch in test_loader:
        if args.max_students is not None and student_idx >= args.max_students:
            break

        recs = explain_fn(model, batch, device)
        for rec in recs:
            rec["student_idx"] = student_idx
            student_idx += 1
            all_records.append(rec)
            #logger.info("Processed student %d | seq_len=%d", rec["student_idx"], rec["seq_len"])

        if student_idx % 20 == 0:
            logger.info("  processed %d students...", student_idx)

    logger.info("Collected %d student records.", len(all_records))

    out_path = run_dir / f"{args.model}_analysis.pkl"
    payload = {
        "model":         args.model,
        "dataset":       args.dataset,
        "num_kcs":       num_kcs,
        "concept_names": concept_names,
        "records":       all_records,
    }
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)
    logger.info("Saved -> %s", out_path)


if __name__ == "__main__":
    main()
