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
    memory matrix M^c and combines them with selective perception weights ρ_t:

        a_t   = FFN([FFN(M^c_t), ·], {N}),  a_t ∈ R^{N×1}       # Raw mastery estimates for all concepts
        θ_t   = a_t  ⊗ c^m_t,              θ_t ∈ R^{N×1}        # Mastery level, masked to annotated concepts only
        α_t   = ρ_t  ⊗ c^m_t,              α_t ∈ R^{N×1}        # Selective perception allocation, numerically equal to β_t (Eq. 5).
        a_i   = FFN(e_t, q̂_t, q_t),        a_i ∈ R+            # Item discrimination / slope.

    Interpretation of parameters:
      • θ_t (mastery level): How well the student has mastered each concept.
                             Derived from the knowledge memory M^c_t via a
                             two-layer row-wise FFN (GELU → tanh).  The
                             multi-hot mask c^m_t zeroes non-annotated concepts,
                             so only annotated concepts contribute to the prediction.
      • α_t / β_t (selective perception): A bounded allocation over annotated
                             concepts. Unlike the original XKT interpretation,
                             this is not treated as item discrimination.
      • a_i (item discrimination): A positive item-side slope controlling how
                             sharply effective ability maps to correctness.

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

  ── MIRT Prediction (2PL-style extension of Eq. 15) ────────────────────────────
    The response probability is computed via the MIRT formula of Reckase [28]:

        P(r̃_t = 1 | θ_t) = σ(c_θ · a_i · (α_t^T θ_t − d_t))

    where:
      • α_t^T θ_t : dot product (sum over N concepts) — the student's effective
                    ability on this question, weighted by selective perception.
      • a_i        : item discrimination / slope.
      • d_t        : item difficulty (negative contributes to failure likelihood).
      • c_θ        : preset scalar that scales the ability range, limiting its
                     effect on the logit (Section IV-D: "preset parameter to
                     limit the value of student ability").  Default: 1.0.

Interpretability note:
  The parameters θ_t, α_t, a_i, and d_t are interpretable as mastery, selective
  perception, item discrimination, and difficulty respectively. Separating α_t
  from a_i avoids overloading selective perception with IRT discrimination.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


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
        use_engagement: bool = True,
        use_dina: bool = True,
        use_item_disc: bool = True,
        item_disc_min: float = 0.25,
        item_disc_max: float = 3.0,
        guess_ceiling: float = 0.15,
        tanh_difficulty: bool = False,
        kc_attention_mode: str = "hard",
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
            use_engagement: Whether to use engagement features in the MIRT model.
            use_dina: Whether to apply DINA-style slip/guess modulation from the engagement module.
            use_item_disc: Whether to learn a positive item discrimination
                          scalar a_i separate from selective perception rho.
            item_disc_min: Lower bound for item discrimination a_i.
            item_disc_max: Upper bound for item discrimination a_i.
            guess_ceiling: Upper bound for the item-level guessing probability.
                          The historical value is 0.15; 0.5 is used only in the
                          planned wider-ceiling sensitivity analyses.
            tanh_difficulty: Whether to use tanh activation for difficulty FFN. Uses sigmoid by default.  Tanh allows difficulty to be in (−1, 1) rather than (0, 1),
                             which aligns with the mastery θ_t range and improves interpretability.
        """
        super().__init__()

        self.attr_dim = attr_dim
        self.c_theta = c_theta
        self.use_engagement = use_engagement
        self.use_dina = use_dina
        self.use_item_disc = use_item_disc
        self.item_disc_min = item_disc_min
        self.item_disc_max = item_disc_max
        if not 0.0 < float(guess_ceiling) <= 0.9:
            raise ValueError(
                "guess_ceiling must be > 0 and <= 0.9 so the response remains "
                f"monotone with slip <= 0.1; got {guess_ceiling!r}."
            )
        self.guess_ceiling = float(guess_ceiling)
        self.tanh_difficulty = tanh_difficulty
        if kc_attention_mode not in {"hard", "soft"}:
            raise ValueError(
                "kc_attention_mode must be 'hard' or 'soft', "
                f"got {kc_attention_mode!r}."
            )
        self.kc_attention_mode = kc_attention_mode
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
        if self.tanh_difficulty:
            # Tanh should allow difficulty values to be in the range of (−1, 1) rather than (0, 1),
            # This brings it to the same range as the mastery θ_t, which is also in (−1, 1).
            # Which allows for better interpretability of the difference α^Tθ - d_t in the MIRT formula.
            # And better interaction between the two terms in the MIRT formula, as they are now in the same range.
            # Avoiding saturation of values
            self.difficulty_ffn = nn.Sequential(
                nn.Linear(diff_input_dim, diff_hidden_dim),
                nn.Tanh(),
                nn.Linear(diff_hidden_dim, 1),
                nn.Tanh(),
            )
        else:
            self.difficulty_ffn = nn.Sequential(
                nn.Linear(diff_input_dim, diff_hidden_dim),
                nn.Tanh(),
                nn.Linear(diff_hidden_dim, 1),
                nn.Sigmoid(),
            )

        # ── Item Discrimination Network (2PL-style slope) ───────────────────
        # XKT's rho/beta is now interpreted as selective perception: a bounded
        # allocation over relevant concepts.  Item discrimination a_i is learned
        # separately as a positive item-side slope, initialised near 1.0.
        disc_input_dim = attr_dim + 2 * d_q
        disc_hidden_dim = max(disc_input_dim // 2, 1)
        if use_item_disc:
            self.discrimination_ffn = nn.Sequential(
                nn.Linear(disc_input_dim, disc_hidden_dim),
                nn.Tanh(),
                nn.Linear(disc_hidden_dim, 1),
            )
            # Set the final layer bias to produce a_i ≈ 1.0 at initialisation.
            disc_unit = (1.0 - item_disc_min) / (item_disc_max - item_disc_min)
            disc_bias = torch.logit(torch.tensor(disc_unit))
            nn.init.zeros_(self.discrimination_ffn[-1].weight)
            nn.init.constant_(self.discrimination_ffn[-1].bias, float(disc_bias))
        else:
            self.discrimination_ffn = None

        # Learnable parameters for guess and slip
        self.learnable_guess = nn.Parameter(torch.tensor(0.05))  # Initial guess rate
        self.learnable_slip = nn.Parameter(torch.tensor(0.05))   # Initial slip rate

        # eng_proj removed: MIRT now receives g_slip directly from the
        # engagement module. g_guess is computed here from the question embedding.

        # ── Item-level guess parameter (ENGAGEMENT.md §8) ────────────────────
        # g_guess ∈ (0, guess_ceiling): item-level base rate of answering
        # correctly without knowledge.
        # This is item-level (e.g. MCQ base-rates) rather than student/session-level,
        # so it is computed from the question embedding q_t rather than h_e_sg.
        # The ceiling is constrained so g_guess + g_slip_max (0.10) <= 1.
        self.guess_head = nn.Linear(d_q, 1)

    def forward(
        self,
        M_t: torch.Tensor,
        beta_t: torch.Tensor,
        c_m_t: torch.Tensor,
        q_t: torch.Tensor,
        q_hat: torch.Tensor,
        rho_t: torch.Tensor,
        e_t: torch.Tensor = None,
        g_slip: Optional[torch.Tensor] = None,
        return_difficulty: bool = False,
    ):
        """
        Compute the predicted response probability for time step t (Eq. 15–17)
        with optional DINA slip/guess modulation (ENGAGEMENT.md §8).

        Args:
            M_t:    Knowledge memory matrix M^c_{t-1}.          Shape: [B, N, d_m]
            beta_t: Selective perception weights β_t (Eq. 5).   Shape: [B, N, 1]
            c_m_t:  Multi-hot concept vector c^m_t.              Shape: [B, N]
            q_t:    Full question embedding q̃_t ⊕ q̂_t (Eq. 3). Shape: [B, d_q]
            q_hat:  Pre-trained qid embedding q̂_t (Eq. 3).      Shape: [B, d_q]
            rho_t:  Raw perception weights ρ_t (Eq. 6).          Shape: [B, N, 1]
            e_t:    Pre-processed attribute features e_t (Eq. 2). Shape: [B, attr_dim]
                    Pass None (or omit) when attr_dim = 0.
            g_slip:  DINA slip probability from EngagementModule.  Shape: [B]
                    ∈ (0, 0.10). Pass None when use_engagement=False.
            return_difficulty: If True, append the differentiable difficulty
                    tensor d_t to the returned tuple for regularisation.

        Returns:
            p_t:           Response probability P(r̃_t = 1 | θ_t).  Shape: [B]
            ability_flat:  Raw ability scalar α^Tθ before d_t subtraction.
                           Shape: [B, 1].  Passed to AuxTimePredictor for RT
                           prediction; the RT loss gradient flows back through
                           this to the retrieval layers and M^c_{t-1}.
            sigma_mirt:    IRT mastery probability σ(c_θ · (α^Tθ - d_t)). Shape: [B]
                           Useful for posterior attribution in inspect_model.py.
            g_guess:       Item-level guess probability from guess_head(q_t). Shape: [B]
                           ∈ (0, guess_ceiling). Returned for recording and
                           Bayesian posteriors.
            item_disc:     Item discrimination a_i. Shape: [B].
                           Positive bounded slope; equals 1 when disabled.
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
        theta_t = (
            a_t * c_m_t_exp
            if self.kc_attention_mode == "hard"
            else a_t
        )                                                     # [B, N, 1]

        # α_t = ρ_t ⊗ c^m_t (Eq. 16) — selective perception allocation, masked
        # to annotated concepts.  Item discrimination is modelled separately as
        # a positive scalar a_i below.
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

        # a_i: item discrimination / slope, learned only from item-side inputs.
        # This keeps rho as selective perception rather than overloading it with
        # IRT discrimination.  The bounded scaled-sigmoid parameterisation keeps
        # logits from saturating while making a_i≈1 the neutral starting point.
        if self.use_item_disc:
            if self.attr_dim > 0 and e_t is not None:
                A_t = torch.cat([e_t, q_hat, q_t], dim=-1)      # [B, attr+2dq]
            else:
                A_t = torch.cat([q_hat, q_t], dim=-1)           # [B, 2dq]
            disc_raw = self.discrimination_ffn(A_t)             # [B, 1]
            item_disc = self.item_disc_min + (
                self.item_disc_max - self.item_disc_min
            ) * torch.sigmoid(disc_raw)                         # [B, 1]
        else:
            item_disc = torch.ones_like(d_t)                    # [B, 1]

        # ── Eq. 15: MIRT Prediction ───────────────────────────────────────────

        # α_t^T θ_t: inner product of selective perception and mastery over all N concepts.
        # (α_t * θ_t) element-wise [B, N, 1], then sum over concept dimension → [B, 1].
        ability = (alpha_t * theta_t).sum(dim=1)              # [B, 1]

        # With softmax ρ, ability = Σ_k softmax_k · θ_k is a convex combination
        # of θ values.  Since θ ∈ (−1, 1) and softmax weights sum to 1 over
        # annotated KCs, ability ∈ (−1, 1) naturally regardless of concept count.
        # No external normalisation needed.
        ability_flat = ability                                         # [B, 1]

        # ── DINA-style slip/guess modulation (ENGAGEMENT.md §8) ──────────────
        # g_guess computed from question embedding (item-level base rate).
        # σ_MIRT = σ(c_θ · a_i · (α^Tθ − d_t))  — 2PL-style IRT probability
        # p_t = (1 − g_slip) · σ_MIRT + g_guess · (1 − σ_MIRT)
        #
        # g_guess ∈ (0, guess_ceiling): item-level MCQ base-rate from q_t.
        # g_slip  ∈ (0, 0.10): session-level RT anomaly nudge from h_e.
        # Combined: p_t ∈ (0, 1) is guaranteed (g_guess + g_slip_max < 1).

        sigma_mirt = torch.sigmoid(self.c_theta * item_disc * (ability - d_t))  # [B, 1]

        if self.use_dina:
            guess = self.guess_ceiling * torch.sigmoid(
                self.guess_head(q_t)
            ).squeeze(-1)  # [B]
            if g_slip is None:
                slip = self.learnable_slip.clamp(0, 0.10)  # Scalar slip rate when engagement is disabled
            else:
                slip = g_slip.clamp(0, 0.10)  # Ensure slip is in (0, 0.10)
                slip = slip.unsqueeze(-1)  # [B, 1] for broadcasting

            p_t = (1.0 - slip) * sigma_mirt + guess.unsqueeze(-1) * (1.0 - sigma_mirt)  # [B, 1]
        else:
            guess = torch.zeros_like(sigma_mirt)  # [B] No guessing when DINA is disabled
            p_t = sigma_mirt  # Standard MIRT prediction without DINA modulation


        outputs = (
            p_t.squeeze(-1),
            ability_flat,
            sigma_mirt.squeeze(-1),
            guess,
            item_disc.squeeze(-1),
        )  # ([B], [B,1], [B], [B], [B])
        if return_difficulty:
            return (*outputs, d_t.squeeze(-1))
        return outputs
