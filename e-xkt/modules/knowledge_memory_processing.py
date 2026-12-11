"""
Knowledge Memory Processing module for XKT (Section IV-C.3, Equations 11–14).

Huang et al., "XKT: Toward Explainable Knowledge Tracing Model With Cognitive
Learning Theories for Questions of Multiple Knowledge Concepts",
IEEE TKDE, Vol. 36, No. 11, 2024.

This module implements the KMP (Knowledge Memory Processing) component of the
Cognition Processing Network, which updates the concept-wise memory matrix
M^c ∈ R^{N×d_m} after each student interaction.  Each row M^c_i represents
the latent knowledge state for concept c_i.

Grounded in Constructive Learning Theory [Fosnot, 27], KMP models how students
build and refine their understanding over time.  The update has two effects:

  Internalisation (Eq. 12):
    New information absorbed from the current interaction is written into M^c.
    The selective perception weight β_t ensures only concepts relevant to the
    current question receive a meaningful update, providing an explicit and
    interpretable information flow (cf. Section IV-C.3, para. 3).

  Forgetting (Eq. 13):
    Knowledge that is not frequently revisited is gradually attenuated.
    The paper explicitly notes: "forgetting can occur for all knowledge concepts,
    even if they are currently being practiced" — hence the unmasked ρ_t is used
    rather than β_t (which zeroes out non-annotated concepts).

Design note — d_t (concept recency counts):
  d_t ∈ R^{N×1} encodes the recent occurrence frequency of each concept within
  a sliding window of size W.  A larger value means the concept has been
  practised more recently, reducing forgetting.  d_t is computed externally in
  the XKT forward loop (using the rolling window over concept_dists) and passed
  in here, keeping this module stateless.  The window size W is a hyperparameter;
  the paper reports W=18 as optimal on KDD (Section V-F, Fig. 14(a)).

Design note — φ (learnable decay coefficient):
  φ is initialised to a small positive value and learned during training.
  The network learns the appropriate sign and magnitude to produce the correct
  forgetting behaviour for the dataset (Eq. 13).

Design note — stateless interface:
  KMP receives M^c_{t-1} and returns M^c_t.  The outer XKT loop holds and
  threads M_t across time steps, consistent with the stateless conventions
  used by AMP and SelectivePerception.
"""

import torch
import torch.nn as nn
from typing import Optional


class KnowledgeMemoryProcessing(nn.Module):
    """
    Knowledge Memory Processing (KMP) — Cognition Processing Network component
    (Section IV-C.3, Equations 11–14).

    Updates the concept-wise knowledge memory matrix M^c ∈ R^{N×d_m} via:

        M^c_t = KMP(M^c_{t-1}, M^I_t, M^F_t, ι^w_t)          (Eq. 11)

    ── Internalisation (Eq. 12) ────────────────────────────────────────────────
        int_t   = FFN(ι^w_t, {d_m}),        int_t  ∈ R^{1×d_m}
        M^I_t   = β_t  *  int_t,            M^I_t  ∈ R^{N×d_m}

    `*` denotes matrix multiplication (outer product of β_t [N,1] and int_t
    [1,d_m]).  β_t zeros out concepts not annotated on the current question,
    so only annotated concepts receive the internalisation signal.

    ── Forgetting (Eq. 13) ──────────────────────────────────────────────────────
        for_t   = FFN(ι^w_t, {d_m}),        for_t  ∈ R^{1×d_m}
        f̂_t    = σ(Exp(φ × d_t)),          f̂_t   ∈ R^{N×1}
        M^F1_t  = ρ_t  *  for_t,            M^F1_t ∈ R^{N×d_m}
        M^F_t   = M^c_{t-1} ⊗ (1 − σ(f̂_t ⊕̃ M^F1_t))

    φ is a learnable scalar decay coefficient.  d_t ∈ R^{N×1} counts how many
    times each concept appeared within the recent window (more frequent → less
    forgetting).  ⊕̃ broadcasts f̂_t [N,1] across d_m.  The outer ⊗ is
    element-wise: M^F_t captures the portion of M^c_{t-1} that is lost.

    ── Total update (Eq. 14) ───────────────────────────────────────────────────
        M^c_t = M^c_{t-1} + α × M^I_t − γ × M^F_t

    α and γ are learnable scalars balancing internalisation and forgetting.
    """

    def __init__(
        self,
        amp_hidden_dim: int,
        state_dim: int,
    ) -> None:
        """
        Args:
            amp_hidden_dim: Dimension of ι^w_t, the AMP output (Section IV-C.2,
                            Eq. 10) used as input to both FFNs.  256 in experiments.
            state_dim:      d_m — dimension of each row of M^c.  128 in experiments.
        """
        super().__init__()

        # ── Internalisation FFN (Eq. 12): ι^w_t → int_t ∈ R^{d_m} ──────────
        # FFN with "non-shared weights" (paper Section IV-C.1) — separate from
        # the forgetting FFN below.  The paper does not specify the depth or
        # activation for these FFNs; tanh is used for consistency with the
        # paper's general conventions (cf. Eq. 9 and Section IV-D).
        self.internalise_ffn = nn.Sequential(
            nn.Linear(amp_hidden_dim, state_dim),
            nn.Tanh(),
        )

        # ── Forgetting FFN (Eq. 13): ι^w_t → for_t ∈ R^{d_m} ───────────────
        # Separate FFN with independent weights (non-shared, per paper notation).
        # Sigmoid activation: the output is a gate-like signal in (0, 1)
        # that modulates the forgetting mask M^F_t.
        self.forget_ffn = nn.Sequential(
            nn.Linear(amp_hidden_dim, state_dim),
            nn.Sigmoid(),
        )

        # ── φ: learnable decay coefficient (Eq. 13) ──────────────────────────
        # Scales d_t inside the exponential to control the curvature of the
        # forgetting curve.  Initialised to a small positive value; the network
        # learns the correct magnitude (and effective sign via interaction with
        # the subsequent sigmoid and the γ coefficient in Eq. 14).
        self.phi = nn.Parameter(torch.tensor(0.01))

        # ── α, γ: learnable update coefficients (Eq. 14) ─────────────────────
        # α weights the internalisation effect M^I_t (positive contribution).
        # γ weights the forgetting effect M^F_t (negative contribution).
        # Both are initialised to small positive values following the paper.
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.gamma = nn.Parameter(torch.tensor(0.1))

        # α, γ are kept for the no-engagement fallback (use_engagement=False).
        # When g_intern/g_forget are provided by the EngagementModule, these
        # parameters are bypassed and receive no gradient from that path.

    def forward(
        self,
        M_prev: torch.Tensor,
        iota_w_t: torch.Tensor,
        beta_t: torch.Tensor,
        rho_t: torch.Tensor,
        d_t: torch.Tensor,
        g_intern=None,
        g_forget=None,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Execute one KMP step for time step t (Eq. 11–14).

        Args:
            M_prev:   Previous knowledge memory M^c_{t-1}.    Shape: [B, N, d_m]
            iota_w_t: AMP ability representation ι^w_t.       Shape: [B, amp_hidden_dim]
            beta_t:   Selective perception weights β_t.        Shape: [B, N, 1]
            rho_t:    Raw attention weights ρ_t.               Shape: [B, N, 1]
            d_t:      Concept recency counts within window W.  Shape: [B, N, 1]
            g_intern: Internalisation gate from EngagementModule. Shape: [B] or None
                      ∈ (0, 1). Replaces scalar alpha when provided.
            g_forget: Forgetting gate from EngagementModule.      Shape: [B] or None
                      ∈ (0, 1). Replaces scalar gamma when provided.

        Returns:
            M_t:      Updated knowledge memory M^c_t.         Shape: [B, N, d_m]
        """

        # ── Eq. 12: Internalisation ───────────────────────────────────────────

        # int_t = FFN(ι^w_t, {d_m}),  int_t ∈ R^{1×d_m}
        # Project the AMP ability state to the memory dimension.
        # Unsqueeze to [B, 1, d_m] for broadcasting against β_t [B, N, 1].
        int_t = self.internalise_ffn(iota_w_t).unsqueeze(1)  # [B, 1, d_m]

        # M^I_t = β_t * int_t,  M^I_t ∈ R^{N×d_m}
        # The paper uses * for matrix multiplication of β_t [N,1] and int_t [1,d_m],
        # which is equivalent to the outer product — naturally achieved here by
        # broadcasting: [B, N, 1] * [B, 1, d_m] → [B, N, d_m].
        # Concepts not annotated (β_t = 0) receive no internalisation signal.
        M_I_t = beta_t * int_t                               # [B, N, d_m]

        # ── Eq. 13: Forgetting ────────────────────────────────────────────────

        # for_t = FFN(ι^w_t, {d_m}),  for_t ∈ R^{1×d_m}
        # Independent FFN — separate weights from internalise_ffn (non-shared).
        # Unsqueeze to [B, 1, d_m] for broadcasting against ρ_t [B, N, 1].
        for_t = self.forget_ffn(iota_w_t).unsqueeze(1)       # [B, 1, d_m]

        # f̂_t = σ(Exp(φ × d_t)),  f̂_t ∈ R^{N×1}
        # Concept-level forgetting scalar: concepts practised recently (high d_t)
        # have a larger f̂_t.  The sigmoid bounds the value to (0, 1).
        # φ (self.phi) scales the sensitivity to recent practice frequency.
        f_hat_t = torch.sigmoid(torch.exp(self.phi * d_t))   # [B, N, 1]

        # M^F1_t = ρ_t * for_t,  M^F1_t ∈ R^{N×d_m}
        # Content-aware forgetting: the forgetting gate is modulated by ρ_t,
        # giving each concept a direction and magnitude in memory space.
        # Broadcasting: [B, N, 1] * [B, 1, d_m] → [B, N, d_m].
        M_F1_t = rho_t * for_t                               # [B, N, d_m]

        # M^F_t = M^c_{t-1} ⊗ (1 − σ(f̂_t ⊕̃ M^F1_t))
        # ⊕̃ is element-wise addition with broadcasting: [B,N,1] + [B,N,d_m] → [B,N,d_m].
        # σ maps to (0, 1); (1 − σ(...)) gives the fraction of each memory cell
        # to *remove* — i.e. M^F_t is the quantity subtracted from M^c_{t-1}.
        # ⊗ is element-wise (Hadamard) multiplication with M^c_{t-1}.
        M_F_t = M_prev * (1.0 - torch.sigmoid(f_hat_t + M_F1_t))  # [B, N, d_m]

        # ── Eq. 14: Total memory update ───────────────────────────────────────────
        # With engagement: g_intern gates internalisation; g_forget gates forgetting.
        # Without engagement: fallback to learnable scalars alpha and gamma.

        gamma = self.gamma if g_forget is None else g_forget.unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1]
        alpha = self.alpha if g_intern is None else g_intern.unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1]

        internalise_update = alpha * M_I_t
        forget_update = gamma * M_F_t
        M_t = M_prev + internalise_update - forget_update  # [B, N, d_m]

        if not return_diagnostics:
            return M_t

        batch_size = M_prev.shape[0]
        alpha_value = self.alpha.expand(batch_size) if g_intern is None else g_intern
        gamma_value = self.gamma.expand(batch_size) if g_forget is None else g_forget
        memory_norm = M_prev.flatten(1).norm(dim=1)
        forget_update_norm = forget_update.flatten(1).norm(dim=1)
        diagnostics = {
            "internalise_coefficient": alpha_value,
            "forget_coefficient": gamma_value,
            "internalise_update_norm": internalise_update.flatten(1).norm(dim=1),
            "forget_update_norm": forget_update_norm,
            "forget_update_ratio": forget_update_norm / memory_norm.clamp_min(1e-8),
            "memory_norm_pre_update": memory_norm,
        }
        return M_t, diagnostics
