"""
Engagement Module for e-XKT (Section 5 of DESIGN.md).

Infers a scalar engagement estimate ε_t ∈ (0,1) at each step from the
previous step's response time and interaction embedding.  The hidden state
h^e_t accumulates engagement dynamics recurrently over the session.

Architecture:
    ι^e_t  = Cat(rt_{t-1}, qa_{t-1})             [B, 1 + d_a]
    h^e_t  = GRUCell(ι^e_t, h^e_{t-1})           [B, d_e]
    ε_t    = σ(W_ε · h^e_t + b_ε)                [B]   ∈ (0, 1)

Initial state: h^e_0 = 0, rt_0 = 0, qa_0 = 0 (neutral prior → ε_0 ≈ 0.5).

The module is stateless (hidden state passed in and returned); the outer
XKT forward loop manages state across time steps.

Leakage-safety: all inputs are from step t-1 (shifted by one).  ε_t is
passed to MIRT and AMP/KMP to modulate predictions and memory updates,
all of which are safe uses per §3 of DESIGN.md.
"""

from typing import Tuple

import torch
import torch.nn as nn


class EngagementModule(nn.Module):
    """
    GRU-based engagement module (§5, DESIGN.md).

    Produces a scalar engagement estimate ε_t ∈ (0,1) per student per step,
    plus the updated recurrent hidden state to pass to the next step.
    """

    GRADIENT_POLICIES = {"detached", "correctness"}
    FORGETTING_MODES = {"global", "rpe"}

    def __init__(
        self,
        d_a: int,
        d_q: int,
        hidden_dim: int = 64,
        gradient_policy: str = "detached",
        forgetting_mode: str = "global",
        forgetting_gradient_policy: str = "detached",
    ) -> None:
        """
        Args:
            d_a:        Dimension of the interaction embedding qa_t (128 in experiments).
            d_q:        Dimension of the question embedding q_t (64 in experiments).
            hidden_dim: d_e — dimension of the engagement hidden state h^e_t.
                        Controls the capacity for modelling multi-step RT patterns.
            gradient_policy: ``detached`` preserves the historical policy where
                        correctness gradients stop before the GRU. ``correctness``
                        lets the slip and internalisation heads train the GRU.
            forgetting_mode: ``global`` leaves forgetting to KMP's learned
                        scalar gamma. ``rpe`` restores a per-step gate inferred
                        from the recurrent response-process state.
            forgetting_gradient_policy: Controls only whether the per-step
                        forgetting head can train the recurrent state through
                        correctness. Other predictive heads continue to follow
                        ``gradient_policy``.
        """
        super().__init__()
        if gradient_policy not in self.GRADIENT_POLICIES:
            raise ValueError(
                "gradient_policy must be one of "
                f"{sorted(self.GRADIENT_POLICIES)}, got {gradient_policy!r}."
            )
        if forgetting_mode not in self.FORGETTING_MODES:
            raise ValueError(
                "forgetting_mode must be one of "
                f"{sorted(self.FORGETTING_MODES)}, got {forgetting_mode!r}."
            )
        if forgetting_gradient_policy not in self.GRADIENT_POLICIES:
            raise ValueError(
                "forgetting_gradient_policy must be one of "
                f"{sorted(self.GRADIENT_POLICIES)}, got "
                f"{forgetting_gradient_policy!r}."
            )
        self.hidden_dim = hidden_dim
        self.gradient_policy = gradient_policy
        self.forgetting_mode = forgetting_mode
        self.forgetting_gradient_policy = forgetting_gradient_policy

        # GRU cell processes Cat(rt_correct [1], rt_incorrect [1], qa_prev [d_a], q_prev [d_q])
        # RT is split into two channels conditioned on previous correctness so the
        # GRU can separately learn "slow-and-correct = careful" vs "slow-and-wrong = idle".
        self.gru_cell = nn.GRUCell(input_size=2 + d_a + d_q, hidden_size=hidden_dim)

        # ── DINA slip projection (ENGAGEMENT.md §8) ──────────────────────────
        # g_slip ∈ (0, 0.10): probability of slipping despite knowing.
        # Tightly bounded to (0, 0.10) — this is a small behavioural nudge driven
        # by RT anomalies (slow-and-wrong pattern), not a free guess correction.
        # g_guess has moved to item-level (see MIRTPredictor.guess_head).
        self.slip_head  = nn.Linear(hidden_dim, 1)

        # ── KMP gate MLPs (ENGAGEMENT.md §8) ─────────────────────────────────
        # g_intern ∈ (0, 1): internalisation efficiency — replaces scalar alpha.
        # Driven by the full GRU state h_e_sg which encodes correctness + RT;
        # learning efficiency legitimately depends on whether answers were correct.
        half = max(hidden_dim // 2, 1)
        self.intern_mlp = nn.Sequential(
            nn.Linear(hidden_dim, half), nn.Tanh(),
            nn.Linear(half, 1), nn.Sigmoid(),
        )

        # Standard P-XKT leaves forgetting to KMP's learned global gamma. The
        # RPE branch reconstructs the rejected per-step gate as an explicit
        # ablation. It is conditional so standard checkpoints retain exactly
        # the same parameter structure as before this experiment.
        self.forget_mlp = None
        if forgetting_mode == "rpe":
            self.forget_mlp = nn.Sequential(
                nn.Linear(hidden_dim, half), nn.Tanh(),
                nn.Linear(half, 1), nn.Sigmoid(),
            )

        # Historical rationale for the standard branch:
        # Long-term memory decay is gradual and session-independent (Ebbinghaus);
        # it is modelled by the fixed learnable scalar gamma in KMPmodule (Eq. 14).
        # Giving the engagement module a forget gate lets the network use it as an
        # error-correction shortcut (spike g_forget≈1 on failure → wipe memory →
        # correct the over-prediction), which is exactly the degenerate behaviour
        # observed in training.  KMP falls back to gamma when g_forget=None.

    def forward(
        self,
        rt_prev: torch.Tensor,      # [B, 1]  normalised RT at t-1 (0.0 = missing)
        r_prev: torch.Tensor,       # [B, 1]  binary correctness at t-1 (0 or 1)
        qa_prev: torch.Tensor,      # [B, d_a] interaction embedding at t-1
        q_prev: torch.Tensor,       # [B, d_q] question embedding at t-1
        eng_h_prev: torch.Tensor,   # [B, hidden_dim] engagement hidden state at t-1
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Execute one engagement step.

        Returns:
            h_e_t:      GRU hidden state (live gradients — for AuxTimePredictor). [B, d_e]
            g_slip_t:   DINA slip probability.                                    [B] ∈ (0, 0.10)
            g_intern_t: KMP internalisation gate.                                 [B] ∈ (0, 1)
            g_forget_t: RPE-conditioned forgetting coefficient in ``rpe`` mode;
                        otherwise None so KMP uses its learned global gamma.
        Note:
            Slip and internalisation follow ``gradient_policy``. The optional
            forgetting gate follows ``forgetting_gradient_policy`` so its
            correctness route can be isolated without changing the other heads.
            g_guess is now an item-level parameter computed inside MIRTPredictor
            from the question embedding q_t (see mirt_predictor.py).
        """
        # ι^e_t = Cat(rt_correct_{t-1}, rt_incorrect_{t-1}, qa_{t-1}, q_{t-1})
        rt_correct   = rt_prev * r_prev           # [B, 1]
        rt_incorrect = rt_prev * (1.0 - r_prev)  # [B, 1]
        iota_e = torch.cat(
            [rt_correct, rt_incorrect, qa_prev, q_prev], dim=-1
        )  # [B, 2 + d_a + d_q]

        # h^e_t = GRUCell(ι^e_t, h^e_{t-1})  — live gradients kept for RT loss
        h_e_t = self.gru_cell(iota_e, eng_h_prev)        # [B, hidden_dim]

        # Historical runs use ``detached``: only ART (via time_predictor → h_e_t)
        # trains the GRU. A4b uses ``correctness`` so the existing slip and
        # internalisation heads also pass correctness-loss gradients to it.
        h_e_sg = (
            h_e_t.detach()
            if self.gradient_policy == "detached"
            else h_e_t
        )                                                   # [B, hidden_dim]

        # g_slip ∈ (0, 0.10): tightly bounded slip from behavioural RT pattern.
        g_slip_t   = 0.10 * torch.sigmoid(self.slip_head(h_e_sg)).squeeze(-1)  # [B]

        # g_intern ∈ (0, 1): driven by full GRU state (correctness + RT).
        g_intern_t = self.intern_mlp(h_e_sg).squeeze(-1)  # [B]

        # The forgetting branch may independently stop or restore gradients to
        # the recurrent response-process state.
        h_forget = (
            h_e_t.detach()
            if self.forgetting_gradient_policy == "detached"
            else h_e_t
        )
        g_forget_t = (
            self.forget_mlp(h_forget).squeeze(-1)
            if self.forget_mlp is not None
            else None
        )

        return h_e_t, g_slip_t, g_intern_t, g_forget_t
