"""
MIRT-Based Neural Predictor for XKT (Section IV-D, Equations 15–17).

Huang et al., "XKT: Toward Explainable Knowledge Tracing Model With Cognitive
Learning Theories for Questions of Multiple Knowledge Concepts",
IEEE TKDE, Vol. 36, No. 11, 2024.

This module implements the MIRT-based Neural Predictor, the final component of
XKT, which combines psychometric interpretability with deep learning accuracy.

The predictor consists of two sub-networks and a MIRT scoring formula:

  ── Cueing Retrieval Network (Eq. 16) ──────────────────────────────────────────
    Retrieves concept-wise knowledge states θ_t ∈ R^{N×1} from the knowledge
    memory matrix M^c and computes the discrimination vector α_t ∈ R^{N×1}:

        a_t   = FFN([FFN(M^c_t), ·], {N}),  a_t ∈ R^{N×1}       # Raw mastery estimates for all concepts
        θ_t   = a_t  ⊗ c^m_t,              θ_t ∈ R^{N×1}        # Mastery level, masked to annotated concepts only
        α_t   = ρ_t  ⊗ c^m_t,              α_t ∈ R^{N×1}        # Note: α_t is numerically equal to β_t (Eq. 5), so the pre-computed β_t can be used directly.

    Interpretation of parameters:
      • θ_t (mastery level): How well the student has mastered each concept.
                             Derived from the knowledge memory M^c_t via a
                             two-layer row-wise FFN (GELU → tanh).  The
                             multi-hot mask c^m_t zeroes non-annotated concepts,
                             so only annotated concepts contribute to the prediction.
      • α_t (discrimination): How discriminative (informative) each concept is
                             for this question.  Taken directly from β_t = ρ_t ⊗ c^m_t
                             (the Selective Perception output, Eq. 5), which is
                             numerically identical to the paper's α_t = ρ_t ⊗ c^m_t.
                             This avoids redundant computation while maintaining
                             full paper fidelity (the paper's SP docstring notes
                             this equivalence explicitly).

    Architecture note on Eq. 16's self-referential `a_t` notation:
        a_t = FFN([FFN(M^c_t), a_t], {N})
    This notation is ambiguous — `a_t` appears on both sides of the assignment.
    It is NOT the AMP ability memory cell state of the same name (Eq. 9); note
    that Algorithm 1 (line 7) calls mirt-pred *before* amprocessing, so the AMP
    output for the current step is not yet available at prediction time.
    Rather, `a_t` here is a local variable: the paper reuses the same symbol to
    label the intermediate result of the inner FFN and the final output.  The
    `{N}` in curly braces is the output-dimension spec (FFN notation established
    in Section IV-B), so the equation reads as a two-step projection:
        intermediate = FFN(M^c_t)          (inner, GELU)
        a_t          = FFN(intermediate, N) (outer, tanh, one scalar per concept)
    The activation order — GELU then tanh — follows the diagram (Fig. 5),
    reading the cueing retrieval network top-to-bottom: gelu box precedes tanh
    box.  tanh bounds the final mastery estimate to (−1, 1), a psychometrically
    natural range for a latent ability parameter.

  ── Item Difficulty Network (Eq. 17) ───────────────────────────────────────────
    Estimates a normalised item difficulty scalar d_t ∈ R from multiple question
    features:

        D_t = Concat(e_t, q̂_t, q_t, ρ_t)
        d_t = FFN(D_t, {1}),  d_t ∈ R

    Inputs:
      • e_t  — pre-processed attribute features (Eq. 2): RT, QT, CR, etc.
               Omitted when attr_dim = 0.
      • q̂_t — pre-trained question ID embedding Prembed(qid) (Eq. 3): provides
               a direct question-identity channel independent of semantic features.
      • q_t  — full question embedding q̃_t ⊕ q̂_t (Eq. 3): encodes rich
               semantic information from the question text and concept combination.
      • ρ_t  — raw selective perception weights (Eq. 6): provides structural
               information about which knowledge concepts are relevant to the question.
    The paper notes "The activation functions tanh and σ are applied during the
    feed-forward process", so the difficulty FFN uses tanh → sigmoid.

  ── MIRT Prediction (Eq. 15) ───────────────────────────────────────────────────
    The response probability is computed via the MIRT formula of Reckase [28]:

        P(r̃_t = 1 | θ_t) = σ(c_θ · (α_t^T θ_t − d_t))

    where:
      • α_t^T θ_t : dot product (sum over N concepts) — the student's effective
                    ability on this question, weighted by concept discrimination.
      • d_t        : item difficulty (negative contributes to failure likelihood).
      • c_θ        : preset scalar that scales the ability range, limiting its
                     effect on the logit (Section IV-D: "preset parameter to
                     limit the value of student ability").  Default: 1.0.

Interpretability note:
  The parameters θ_t, α_t, and d_t are directly interpretable as psychometric
  quantities (mastery, discrimination, difficulty), echoing traditional MIRT
  models.  This is the primary explainability contribution of XKT, as illustrated
  in Fig. 1 and Fig. 10 of the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MIRTPredictor(nn.Module):
    """
    MIRT-based Neural Predictor — XKT output component (Section IV-D, Eq. 15–17).

    Combines a Cueing Retrieval Network (Eq. 16) and an Item Difficulty Network
    (Eq. 17) to produce a response probability via the MIRT formula (Eq. 15).

    This module is stateless: all inputs are tensors from the current time step.
    """

    def __init__(
        self,
        state_dim: int,
        num_concepts: int,
        d_q: int,
        attr_dim: int = 0,
        c_theta: float = 1.0,
    ) -> None:
        """
        Args:
            state_dim:    d_m — dimension of each row of M^c (128 in experiments).
                          Used as the width of the cueing retrieval FFN.
            num_concepts: N — number of knowledge concepts.  Sets the output
                          width of the retrieval network (one scalar per concept)
                          and the size of the ρ_t slice in D_t (Eq. 17).
            d_q:          Question embedding dimension (64 in experiments).
                          Both q̂_t and q_t have this dimension.
            attr_dim:     Dimension of pre-processed attribute features e_t (Eq. 2).
                          Set to 0 when no attribute features are used; e_t is
                          then omitted from the D_t concatenation (Eq. 17).
            c_theta:      c_θ — preset scaling parameter in the MIRT formula
                          (Eq. 15) that limits the effective range of student
                          ability.  The paper treats this as a hyperparameter;
                          default 1.0 is standard.
        """
        super().__init__()

        self.attr_dim = attr_dim
        self.c_theta = c_theta

        # ── Cueing Retrieval Network — inner FFN (Eq. 16) ────────────────────
        # Applied row-wise to each of the N concept vectors in M^c_t.
        # nn.Linear naturally broadcasts over all leading dimensions, so it
        # processes [B, N, d_m] → [B, N, d_m] in a single call.
        # Activation: GELU — top entry in the cueing retrieval block of Fig. 5,
        # reading top-to-bottom.  GELU allows richer non-linear feature mixing
        # before the mastery scalar is committed.
        self.retrieval_inner = nn.Linear(state_dim, state_dim)

        # ── Cueing Retrieval Network — outer FFN (Eq. 16) ────────────────────
        # Maps [B, N, d_m] → [B, N, 1], one mastery scalar per concept.
        # Activation: tanh — bottom entry in Fig. 5, applied last to bound the
        # mastery estimate θ_t to (−1, 1).  A bounded range is psychometrically
        # meaningful: positive → mastered, negative → not mastered.
        self.retrieval_outer = nn.Linear(state_dim, 1)

        # ── Item Difficulty Network (Eq. 17) ─────────────────────────────────
        # D_t = Concat(e_t, q̂_t, q_t, ρ_t),  d_t = FFN(D_t, {1})
        #
        # Input dimension breakdown:
        #   e_t  : [attr_dim]    (omitted when attr_dim = 0)
        #   q̂_t : [d_q]         Prembed(qid) — question ID channel
        #   q_t  : [d_q]         full question embedding (q̃_t + q̂_t)
        #   ρ_t  : [N]           raw perception weights (flattened from [N,1])
        diff_input_dim = attr_dim + 2 * d_q + num_concepts

        # Two-layer FFN with tanh → sigmoid activations (Section IV-D).
        # A hidden dimension of diff_input_dim // 2 is a standard heuristic
        # for a bottleneck projection when the paper doesn't specify.
        diff_hidden_dim = max(diff_input_dim // 2, 1)
        self.difficulty_ffn = nn.Sequential(
            nn.Linear(diff_input_dim, diff_hidden_dim),
            nn.Tanh(),
            nn.Linear(diff_hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        M_t: torch.Tensor,
        beta_t: torch.Tensor,
        c_m_t: torch.Tensor,
        q_t: torch.Tensor,
        q_hat: torch.Tensor,
        rho_t: torch.Tensor,
        e_t: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Compute the predicted response probability for time step t (Eq. 15–17).

        Per Algorithm 1 (line 7), the predictor receives M^c_{t-1} — the memory
        BEFORE the KMP update.  Prediction is made from the student's state prior
        to internalising the current interaction, consistent with the temporal
        ordering: observe question → predict response → update memory.

        Args:
            M_t:    Knowledge memory matrix M^c_{t-1}.          Shape: [B, N, d_m]
                    Used by the Cueing Retrieval Network (Eq. 16) to derive θ_t.
                    Must be the pre-update memory (M^c_{t-1}, not M^c_t), matching
                    Algorithm 1 where mirt-pred is called before kmprocessing.
            beta_t: Selective perception weights β_t (Eq. 5).   Shape: [B, N, 1]
                    Used directly as α_t in Eq. 16 (α_t = ρ_t ⊗ c^m_t = β_t).
                    Non-zero only for concepts annotated on the current question.
            c_m_t:  Multi-hot concept vector c^m_t.              Shape: [B, N]
                    Masks θ_t to annotated concepts only (Eq. 16: θ_t = a_t ⊗ c^m_t).
            q_t:    Full question embedding q̃_t ⊕ q̂_t (Eq. 3). Shape: [B, d_q]
                    Provides rich semantic information to the difficulty network (Eq. 17).
            q_hat:  Pre-trained qid embedding q̂_t (Eq. 3).      Shape: [B, d_q]
                    Supplies the question-identity channel to the difficulty network.
            rho_t:  Raw perception weights ρ_t (Eq. 6).          Shape: [B, N, 1]
                    Provides concept-relevance structure to the difficulty network.
            e_t:    Pre-processed attribute features e_t (Eq. 2). Shape: [B, attr_dim]
                    Pass None (or omit) when attr_dim = 0.

        Returns:
            p_t:    Predicted response probability P(r̃_t = 1 | θ_t). Shape: [B]
                    Bounded in (0, 1) via the MIRT sigmoid (Eq. 15).
        """
        # ── Eq. 16: Cueing Retrieval Network ─────────────────────────────────

        # Inner FFN: applied row-wise to M^c_t [B, N, d_m] → [B, N, d_m].
        # Captures non-linear concept-level feature mixing within memory.
        # Activation: GELU (top of the cueing retrieval block in Fig. 5,
        # reading top-to-bottom — gelu precedes tanh).
        inner = F.gelu(self.retrieval_inner(M_t))             # [B, N, d_m]

        # Outer FFN: projects each concept representation to a scalar mastery level.
        # a_t ∈ R^{N×1}: the raw (unmasked) mastery estimate for every concept.
        # This `a_t` is a local variable — it is NOT the AMP ability memory cell
        # state of the same name (Eq. 9); see module docstring for the notation
        # ambiguity note.
        # Activation: tanh (bottom of Fig. 5 cueing block) — bounds mastery to
        # (−1, 1), a psychometrically natural range for a latent ability parameter.
        a_t = torch.tanh(self.retrieval_outer(inner))         # [B, N, 1]

        # θ_t = a_t ⊗ c^m_t (Eq. 16) — mastery level, masked to annotated concepts.
        # ⊗ denotes the Hadamard product; c^m_t is unsqueezed to [B, N, 1] to match.
        # Concepts not annotated on the current question contribute nothing to
        # the MIRT dot product, providing an interpretable focus on relevant concepts.
        c_m_t_exp = c_m_t.unsqueeze(-1)                       # [B, N, 1]
        theta_t = a_t * c_m_t_exp                             # [B, N, 1]

        # α_t = ρ_t ⊗ c^m_t (Eq. 16) — discrimination parameter, masked to
        # annotated concepts.  This is numerically equal to β_t (Eq. 5), which is
        # already pre-computed and passed in as beta_t (no recomputation needed).
        alpha_t = beta_t                                      # [B, N, 1]

        # ── Eq. 17: Item Difficulty Network ──────────────────────────────────

        # Flatten ρ_t from [B, N, 1] → [B, N] for concatenation into D_t.
        rho_flat = rho_t.squeeze(-1)                          # [B, N]

        # D_t = Concat(e_t, q̂_t, q_t, ρ_t) (Eq. 17).
        # e_t is included only when attribute features are available (attr_dim > 0).
        # The paper explicitly lists e_t first in the concatenation (Eq. 17).
        if self.attr_dim > 0 and e_t is not None:
            D_t = torch.cat([e_t, q_hat, q_t, rho_flat], dim=-1)   # [B, attr+2dq+N]
        else:
            # No attribute features: Concat(q̂_t, q_t, ρ_t) (Eq. 17, attr_dim=0 case).
            D_t = torch.cat([q_hat, q_t, rho_flat], dim=-1)        # [B, 2*d_q + N]

        # d_t = FFN(D_t, {1}) (Eq. 17): scalar difficulty, bounded in (0,1) by sigmoid.
        # "The activation functions tanh and σ are applied during the feed-forward
        # process" (Section IV-D).
        d_t = self.difficulty_ffn(D_t)                        # [B, 1]

        # ── Eq. 15: MIRT Prediction ───────────────────────────────────────────

        # α_t^T θ_t: inner product of discrimination and mastery over all N concepts.
        # (α_t * θ_t) element-wise [B, N, 1], then sum over concept dimension → [B, 1].
        # This scalar captures the student's effective ability on the current question,
        # weighted by each annotated concept's discrimination (selective perception).
        ability = (alpha_t * theta_t).sum(dim=1)              # [B, 1]

        # P(r̃_t = 1 | θ_t) = σ(c_θ · (α_t^T θ_t − d_t))   (Eq. 15)
        # c_θ scales the logit to keep ability values in a practical range.
        # The result is a probability in (0, 1) for each student in the batch.
        p_t = torch.sigmoid(self.c_theta * (ability - d_t))  # [B, 1]

        return p_t.squeeze(-1)                                # [B]
