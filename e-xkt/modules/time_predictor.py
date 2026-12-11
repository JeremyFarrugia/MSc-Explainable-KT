"""
Auxiliary Response Time Predictor for e-XKT (Section 6 of DESIGN.md).

Predicts the normalised response time rt̂_t ∈ (-1,1) as an auxiliary task
alongside the MIRT correctness prediction.  The gradient from the RT loss
backpropagates through ability_flat → MIRT retrieval layers → M^c_{t-1},
encouraging the knowledge memory to encode ability in a way that is jointly
predictive of correctness and speed.

Architecture:
    τ_t      = W_τ · ability_flat + b_τ             [B, 1]   (scalar, can be negative)
    δ_t      = FFN(Cat(q̂_t, ρ^flat_t, ε_t))        [B, 1]
    rt̂_t    = tanh(τ_t + δ_t)                       [B]     ∈ (-1, 1)

Where:
    ability_flat  [B, 1] — α^T θ from MIRT (before d_t subtraction and sigmoid).
                           Shared backprop path: RT loss → MIRT retrieval.
    q̂_t          [B, d_q] — pre-trained question ID embedding from MFE.
    ρ^flat_t      [B, N]  — raw selective perception weights (flattened).
    ε_t           [B]     — engagement estimate (or None → replaced by zeros).

The tanh final activation bounds rt̂_t to (-1,1), matching the normalised RT
range which is clipped to ±3σ then divided by 3 in the data pipeline.

Leakage-safety: rt_t (the actual response time) is NOT an input here; it is
the prediction TARGET.  ability_flat comes from M^c_{t-1} (pre-update memory).
"""

from typing import Optional

import torch
import torch.nn as nn


class AuxTimePredictor(nn.Module):
    """
    Auxiliary response time predictor (§6, DESIGN.md).

    Predicts normalised RT rt̂_t ∈ (-1,1) from the MIRT ability scalar,
    question features, and current engagement estimate.
    """

    def __init__(
        self,
        d_q: int,
        num_concepts: int,
        d_e: int = 64,
        ffn_hidden_dim: int = 64,
        engagement_enabled: bool = True,
    ) -> None:
        """
        Args:
            d_q:           Question embedding dimension (64 in experiments).
            num_concepts:  N — number of knowledge concepts.
            d_e:           Engagement hidden state dimension d_e (64 in experiments).
                           Replaces the scalar eps_t input — the full GRU state
                           is richer and the gradient flows back to train the GRU.
            ffn_hidden_dim: Hidden dimension of the δ_t FFN.
        """
        super().__init__()
        
        self.engagement_enabled = engagement_enabled

        # τ_t = W_τ · ability_flat + b_τ
        # Linear(1, 1) — a single learnable scalar weight and bias.
        # W_τ can learn a negative value (higher ability → faster response → lower RT).
        self.tau_proj = nn.Linear(1, 1, bias=True)

        # δ_t = FFN(Cat(q̂_t, ρ^flat_t, h_e_t))
        # Input: q̂_t [d_q] + ρ_flat [N] + h_e_t [d_e] = d_q + N + d_e
        if not engagement_enabled:
            d_e = 0  # effectively remove h_e_t from the input by setting its dimension to 0
        delta_in_dim = d_q + num_concepts + d_e
        self.delta_ffn = nn.Sequential(
            nn.Linear(delta_in_dim, ffn_hidden_dim),
            nn.Tanh(),
            nn.Linear(ffn_hidden_dim, ffn_hidden_dim),
            nn.Tanh(),
            nn.Linear(ffn_hidden_dim, 1),
        )

    def forward(
        self,
        ability_flat: torch.Tensor,         # [B, 1]  α^T θ from MIRT
        q_hat: torch.Tensor,                # [B, d_q]
        rho_flat: torch.Tensor,             # [B, N]
        h_e: Optional[torch.Tensor] = None, # [B, d_e] or None
    ) -> torch.Tensor:
        """
        Predict normalised RT for the current step.

        Args:
            ability_flat: MIRT ability scalar (α^T θ, before d_t subtraction).
                          Gradient flows back through this to MIRT retrieval layers.
                          Shape: [B, 1]
            q_hat:        Pre-trained question ID embedding q̂_t.  Shape: [B, d_q]
            rho_flat:     Raw selective perception weights ρ_t (squeezed).
                          Shape: [B, N]
            h_e:          Engagement GRU hidden state h^e_t with live gradients.
                          Shape: [B, d_e]. Pass None when use_engagement=False;
                          zeros substituted so the FFN still runs.
                          Gradient path: RT_loss -> FFN -> h_e -> GRUCell weights.

        Returns:
            rt_hat_t: Predicted normalised RT in (-1,1).  Shape: [B]
        """
        tau = self.tau_proj(ability_flat)   # [B, 1]
            
        if not self.engagement_enabled:
            # Exlude engagement hidden state from the input
            delta_in = torch.cat([q_hat, rho_flat], dim=-1)  # [B, d_q + N]
        else:
            delta_in=torch.cat([q_hat, rho_flat, h_e], dim=-1)  # [B, d_q + N + d_e]

        # δ_t = FFN(Cat(q̂_t, ρ^flat_t, (h_e_t)))
        delta = self.delta_ffn(delta_in)    # [B, 1]

        # rt̂_t = tanh(τ_t + δ_t)  ∈ (-1, 1)
        rt_hat = torch.tanh(tau + delta)    # [B, 1]
        return rt_hat.squeeze(-1)           # [B]
