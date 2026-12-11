"""
Selective Perception module for XKT (Section IV-C.1, Equations 5–6).

Huang et al., "XKT: Toward Explainable Knowledge Tracing Model With Cognitive
Learning Theories for Questions of Multiple Knowledge Concepts",
IEEE TKDE, Vol. 36, No. 11, 2024.

This module implements two classes:
  - SelectivePerceptionAttention  (SP-ATT, Eq. 6) — the inner attention mechanism.
  - SelectivePerception           (Eq. 5–6)        — applies the attention and masks
                                                      with the multi-hot concept vector.
"""

import math
import torch
import torch.nn as nn


class SelectivePerceptionAttention(nn.Module):
    """
    SP-ATT: the cross-attention mechanism behind Selective Perception (Eq. 6).

    Computes raw concept attention weights ρ_t ∈ ℝ^{N×1}, one per knowledge
    concept, indicating how relevant each concept is to the current question.

    The question embedding q_t acts as the *query*; each row of the knowledge
    memory matrix M^c_{t-1} acts as a *key*.  There are no value projections —
    the output is the raw attention *score*, not a weighted sum of values.

    SP-ATT returns raw pre-activation scores ρ'_t; the masked softmax
    activation is applied in SelectivePerception where c^m_t is available.
    See rho_activation_decisions.md for the full design rationale.

    Architecture (Eq. 6):
        Q_t  = Linear(q_t)            → [B, d_k, n_heads]
        K_t  = Linear(M^c_{t-1})      → [B, N, d_k, n_heads]
        A⁰_t = (Q_t ⊗̃ K_t) / √d_k  → [B, N, d_k, n_heads]
        A¹_t = Σ_{d_k}(A⁰_t)         → [B, N, n_heads]
        ρ'_t = mean_{n_heads}(A¹_t)   → [B, N, 1]   ← raw scores returned here

    Note: the element-wise multiply ⊗̃ followed by a sum over d_k is
    mathematically equivalent to a scaled dot-product per head:
        Σ_k  Q_t[k,h] · K_t[i,k,h] / √d_k  =  Q_t[:,h]ᵀ K_t[i,:,h] / √d_k
    so this is standard multi-head attention score computation, just expressed
    in the element-wise notation used by the paper.
    """

    def __init__(self, q_dim: int, mem_dim: int, d_k: int, n_heads: int) -> None:
        """
        Args:
            q_dim:   Dimensionality of the question embedding q_t  (d_q in the paper).
            mem_dim: Dimensionality of each row of M^c             (d_m in the paper).
            d_k:     Per-head key/query projection dimension.
            n_heads: Number of attention heads                     (d_head in the paper).
        """
        super().__init__()
        self.d_k = d_k
        self.n_heads = n_heads

        # Eq. 6 — Q_t = FFN(q_t, {d_k, d_head})
        # Projects the question embedding to a [d_k, n_heads] query matrix.
        # Implemented as a single Linear to [d_k * n_heads] then reshaped.
        # No bias: standard practice for Q/K projections in attention.
        self.q_proj = nn.Linear(q_dim, d_k * n_heads, bias=False)

        # Eq. 6 — K_t = FFN(M^c_{t-1}, {d_k, d_head})
        # Applied independently to each of the N concept rows of M^c.
        # Projects each row [d_m] → [d_k * n_heads], reshaped to [d_k, n_heads].
        self.k_proj = nn.Linear(mem_dim, d_k * n_heads, bias=False)

        # No temperature parameter needed: sigmoid activation is used instead
        # of exp, bounding rho to (0, 1) per concept.  No runaway boosting.

    def forward(self, q_t: torch.Tensor, M_c: torch.Tensor) -> torch.Tensor:
        """
        Args:
            q_t: Question embedding at time step t.   Shape: [B, d_q]
            M_c: Knowledge memory matrix M^c_{t-1}.   Shape: [B, N, d_m]

        Returns:
            rho_t: Raw concept attention weights ρ_t. Shape: [B, N, 1]
        """
        B, N, _ = M_c.shape

        # --- Eq. 6: Q_t = FFN(q_t, {d_k, d_head}) --------------------------------
        # Project q_t and reshape to expose the per-head structure.
        Q_t = self.q_proj(q_t).view(B, self.d_k, self.n_heads)       # [B, d_k, n_heads]

        # --- Eq. 6: K_t = FFN(M^c_{t-1}, {d_k, d_head}) -------------------------
        # Project every concept row of M^c independently (via the shared k_proj).
        K_t = self.k_proj(M_c).view(B, N, self.d_k, self.n_heads)    # [B, N, d_k, n_heads]

        # --- Eq. 6: A⁰_t = (Q_t ⊗̃ K_t) / √d_k ----------------------------------
        # ⊗̃ denotes Hadamard (element-wise) multiplication with broadcasting.
        # Q_t is expanded over the N dimension to broadcast against each key.
        # The result is equivalent to computing scaled dot-product scores per head.
        A0_t = Q_t.unsqueeze(1) * K_t / math.sqrt(self.d_k)          # [B, N, d_k, n_heads]

        # --- Eq. 6: A¹_t = Sum(A⁰_t, dim=d_k) -----------------------------------
        # Sum over the d_k dimension (dim 2 in the batched tensor).
        # This completes the dot-product: Σ_k Q[k,h] · K[i,k,h] → one scalar per
        # concept per head.
        A1_t = A0_t.sum(dim=2)                                        # [B, N, n_heads]

        # --- Eq. 6: ρ'_t = Mean(A¹_t, dim=n_heads) ------------------------------
        # Average across attention heads to collapse to one score per concept.
        # It is worth noting there seems to be a typo in the original paper:
        # Eq. 6 states taking the mean across the 1st dimension (concepts), but this would yield a single scalar for the
        # entire question, which doesn't align with the intended output of a weight per concept.
        # Taking the mean across the head dimension (last dimension) is consistent with standard multi-head attention and yields the correct shape.
        rho_prime = A1_t.mean(dim=2, keepdim=True)                    # [B, N, 1]

        # Return raw pre-activation scores ρ'_t.  The masked softmax is
        # applied in SelectivePerception where c^m_t is available.
        return rho_prime                                          # [B, N, 1]


class SelectivePerception(nn.Module):
    """
    Selective Perception — Cognition Processing Network component (Eq. 5–6).

    Grounded in Information Processing Theory [Simon, 1978], selective
    perception models a student's tendency to focus on certain knowledge
    concepts more than others when encountering a multi-concept question,
    depending on their prior knowledge state.

    Given the current question embedding q_t, the previous knowledge memory
    M^c_{t-1}, and the multi-hot concept annotation c^m_t, this module
    computes the selective perception weight vector:

        β_t = ρ_t ⊗ c^m_t    (Eq. 5)

    where ρ_t is the raw attention weight from SP-ATT (Eq. 6) and ⊗ is the
    Hadamard (element-wise) product.  β_t ∈ ℝ^{N×1} is zero for any concept
    not annotated on the current question (via the multi-hot mask), and
    positive for annotated concepts, scaled by their SP-ATT score.

    Both β_t and ρ_t are returned because they serve different downstream roles:
      • β_t is used in Knowledge Memory Processing (KMP) internalisation (Eq. 12)
        and as the discrimination vector α_t in the MIRT predictor (Eq. 16).
      • ρ_t (unmasked) is reused in the KMP forgetting mechanism (Eq. 13) —
        forgetting is NOT limited to annotated concepts — and in the item
        difficulty network (Eq. 16). It is worth noting that Equation 16, effectively
        recalculates β_t for the MIRT predictor, which seems to be redundant as that
        value can be used instead. 
    """

    def __init__(self, q_dim: int, mem_dim: int, d_k: int, n_heads: int, use_softmax: bool = False, normalise_p: bool = False) -> None:
        """
        Args:
            q_dim:   Dimensionality of the question embedding q_t  (d_q in the paper).
            mem_dim: Dimensionality of each row of M^c             (d_m in the paper).
            d_k:     Per-head key/query projection dimension.
            n_heads: Number of attention heads                     (d_head in the paper).
            use_softmax: Whether to apply a masked softmax to ρ_t (default False).
                         The original paper describes an applying an exponential activation to ρ_t
                         However, when unbounded, this can lead to very large values for ρ_t which can cause instability in training and inference.
                         Applying a masked softmax ensures that ρ_t is properly normalized and bounded between 0 and 1, which can lead to more stable training dynamics. 
                         This is a design choice that can be toggled based on empirical performance.
            normalise_p: Whether to normalise the SP-ATT scores ρ_t to have zero mean and unit variance before applying the exponential activation (default False).
                         This can help prevent overflow issues when using the exponential activation, allowing for a wider range of raw scores without risking instability.
                         This is an alternative to using a masked softmax for bounding ρ_t, and can be used in conjunction with it or as a standalone measure depending on
                         empirical performance.
        """
        super().__init__()

        # SP-ATT sub-module (Eq. 6) — computes ρ_t
        self.sp_att = SelectivePerceptionAttention(q_dim, mem_dim, d_k, n_heads)
        self.use_softmax = use_softmax
        self.normalise_p = normalise_p
    def forward(
        self,
        q_t: torch.Tensor,
        M_c: torch.Tensor,
        c_m_t: torch.Tensor,
    ):
        """
        Args:
            q_t:   Question embedding at time step t.    Shape: [B, d_q]
            M_c:   Knowledge memory M^c_{t-1}.           Shape: [B, N, d_m]
            c_m_t: Multi-hot concept vector for q_t.     Shape: [B, N]
                   Entry is 1 if the concept is annotated on q_t, else 0.

        Returns:
            beta_t: Selective perception weights β_t.    Shape: [B, N, 1]
                    Non-zero only for annotated concepts.
            rho_t:  Raw attention weights ρ_t.           Shape: [B, N, 1]
                    Returned for reuse in KMP (Eq. 13) and the MIRT predictor
                    (Eq. 16–17), where unmasked weights are required.
        """
        # Eq. 6: compute raw attention scores ρ'_t from SP-ATT (pre-activation).
        rho_prime = self.sp_att(q_t, M_c)                    # [B, N, 1]

        mask = c_m_t.unsqueeze(-1)                            # [B, N, 1]

        if self.use_softmax:
            # Masked softmax: non-annotated concept logits → -∞ before softmax.
            rho_prime_masked = rho_prime.masked_fill(mask == 0, -1e9)
            rho_t = torch.softmax(rho_prime_masked, dim=1)        # [B, N, 1]
        else:
            # Set max 20 to prevent overflow in exp when using raw scores. 
            # TODO - normalise rho_prime to have zero mean and unit variance before applying exp, to allow for a wider range of raw scores without risking overflow.
            if self.normalise_p: # z-score normalisation of rho_prime before applying exp, to prevent overflow issues.
                rho_prime = (rho_prime - rho_prime.mean(dim=1, keepdim=True)) / (rho_prime.std(dim=1, keepdim=True) + 1e-6)
            rho_t = torch.exp(rho_prime.clamp(max=20))                          # [B, N, 1]

        # Eq. 5: β_t = ρ_t ⊗ c^m_t (non-annotated already 0 after softmax).
        beta_t = rho_t * mask                                 # [B, N, 1]

        return beta_t, rho_t
