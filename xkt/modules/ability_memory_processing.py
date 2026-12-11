"""
Ability Memory Processing module for XKT (Section IV-C.2, Equations 7–10).

Huang et al., "XKT: Toward Explainable Knowledge Tracing Model With Cognitive
Learning Theories for Questions of Multiple Knowledge Concepts",
IEEE TKDE, Vol. 36, No. 11, 2024.

This module implements the AMP (Ability Memory Processing) component of the
Cognition Processing Network, which maintains two coupled hidden states across
interaction time steps:
  - v_t : output hidden state      (analogous to a GRU hidden state)
  - a_t : ability memory cell state (analogous to an LSTM cell state)

Design note — qid representation in Eq. 8:
  The paper lists `qid` as a feature concatenated into ι̃^w_t alongside q_t.
  Since q_t = q̃_t ⊕ q̂_t already contains the qid signal, a naive reading
  suggests redundancy. However, the ⊕ addition entangles q̂_t with the
  semantic features q̃_t, preventing the AMP gates from attending to question
  identity independently. By passing q̂_t = Prembed(qid) explicitly as a
  separate slice, the gating mechanisms receive a clean, unentangled
  question-identity channel — the same reason Eq. 4 adds Embed(qid, 1) again
  on top of qa_t.

  Concretely: this module accepts q_hat (the d_q-dimensional Prembed output
  returned by MultiFeatureEmbedding) rather than introducing a new embedding
  layer, reusing existing parameters and providing the richest available
  pure-identity representation.

Design note — stateless interface:
  AMP is implemented as a stateless nn.Module; v_t and a_t are passed in and
  returned rather than stored internally. This follows PyTorch conventions
  (e.g. LSTMCell / GRUCell) and lets the outer XKT loop manage the state
  tensors across time steps, initialising them to zeros before the sequence.
"""

import torch
import torch.nn as nn


class AbilityMemoryProcessing(nn.Module):
    """
    Ability Memory Processing (AMP) — Cognition Processing Network component
    (Section IV-C.2, Equations 7–10).

    Grounded in Problem-Solving Theory (Newell et al. [25]) and Information
    Processing Theory (Simon [26]), AMP models the student's ability to retrieve
    and apply relevant knowledge from long-term memory when solving a question.
    A student's performance depends on this retrieval ability — AMP captures
    its evolution through a modified recurrent cell that combines GRU-style
    gating with an LSTM-like cell state (the ability memory a_t).

    Unlike Selective Perception, which focuses on the *content* of knowledge
    concepts, AMP focuses on the *student's ability* to use that content —
    its input therefore includes the interaction between the student and the
    question (qa_t and qid), not just the question features.

    ── Input construction (Eq. 8) ──────────────────────────────────────────────
        ι̃^w_t = Concat(q_t, qa_t, qid, ρ_t)

    where:
      q_t   — question embedding from MultiFeatureEmbedding (Eq. 3)         [B, d_q]
      qa_t  — interaction activity embedding from MFE (Eq. 4)               [B, d_a]
      qid   — q̂_t = Prembed(qid) from MFE (Eq. 3), passed in as q_hat      [B, d_q]
              Reuses the d_q-dimensional pre-trained question ID embedding
              as a separate, unentangled channel for the AMP gate computations.
      ρ_t   — raw (unmasked) selective perception weights from SP-ATT (Eq. 6) [B, N]
              Note: the unmasked ρ_t is used here rather than β_t, because the
              student's ability is shaped by all knowledge concepts in memory,
              not only those annotated on the current question.

    ── Modified recurrent update (Eq. 9) ───────────────────────────────────────
        z_t  = σ(W^S_{wz} ι̃^w_t + W^S_{vz} v_{t-1} + b^S_z)
        r_t  = σ(W^S_{wr} ι̃^w_t + W^S_{vr} v_{t-1} + b^S_r)
        ṽ_t  = tanh(W^S_{wv} ι̃^w_t + W^S_{vv} [r_t * v_{t-1}] + b^S_v)
        a_t  = r_t * a_{t-1} + z_t * tanh(W^S_{wa} ι̃^w_t + W^S_{va} v_{t-1} + b^S_a)
        Ψ_t  = (1 − z_t) ⊗̃ a_{t-1}
        v_t  = Ψ_t + z_t ⊗̃ ṽ_t

    Role of each term:
      z_t  — update gate: how much new information from ṽ_t enters v_t.
      r_t  — dual-purpose gate: resets v_{t-1} in the candidate ṽ_t computation
             (GRU-style) *and* selectively forgets a_{t-1} in the ability memory
             update (LSTM forget-gate style).
      ṽ_t  — candidate hidden state: proposed new ability given the current input.
      a_t  — ability memory cell state: long-running accumulation of student ability,
             described as "based on cell states of a modified LSTMCell" in the paper.
      Ψ_t  — the "minor normalised value" (paper notation): carry-over from a_{t-1},
             weighted by how much the update gate leaves unchanged (1 − z_t).
      v_t  — output hidden state: crucially uses a_{t-1} (via Ψ_t), not v_{t-1},
             as the carry-over — distinguishing AMP from a standard GRU.

    ── Residual output (Eq. 10) ────────────────────────────────────────────────
        ι^w_t = Linear(Concat(qa_t, v_t))

    The paper applies a residual technique: qa_t is re-concatenated with v_t
    before the linear projection to reduce possible information loss of the
    interaction features. The paper notes Linear is "optional"; we include it
    so the model can learn to project [d_a + hidden_dim] → hidden_dim.

    ι^w_t is then forwarded to Knowledge Memory Processing (KMP, Eq. 11–14).
    """

    def __init__(
        self,
        num_questions: int,
        d_q: int,
        d_a: int,
        num_concepts: int,
        hidden_dim: int = 256,
    ) -> None:
        """
        Args:
            num_questions: M — no longer used directly (kept for API clarity; the
                           caller obtains q̂_t from MultiFeatureEmbedding and
                           passes it in as q_hat).
            d_q:           Question embedding dimension d_q (64 in experiments).
            d_a:           Interaction activity embedding dimension d_a (128 in experiments).
            num_concepts:  N — number of knowledge concepts; determines the size
                           of the ρ_t vector concatenated into ι̃^w_t (Eq. 8).
            hidden_dim:    Dimension of both hidden states v_t and a_t.
                           The paper's experiment settings report 256.
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.d_a = d_a
        self.d_q = d_q

        # No qid embedding is needed here: q̂_t = Prembed(qid) is already
        # computed by MultiFeatureEmbedding and passed in as q_hat, reusing
        # those parameters (see module docstring for the design rationale).

        # Total dimension of the concatenated input ι̃^w_t (Eq. 8):
        #   q_t [d_q]  +  qa_t [d_a]  +  q_hat [d_q]  +  ρ_t [N]
        input_dim = d_q + d_a + d_q + num_concepts

        # ── Modified recurrent gate weights (Eq. 9) ──────────────────────────
        # Each gate uses separate weight matrices for the input ι̃^w_t (W^S_{w*})
        # and the previous hidden state v_{t-1} (W^S_{v*}), matching the paper's
        # notation.  Biases b^S_* are absorbed into the input-side projection
        # (bias=True by default in nn.Linear); the recurrent projections have
        # bias=False to avoid double-counting.

        # z_t = σ(W^S_{wz} ι̃^w_t + W^S_{vz} v_{t-1} + b^S_z)
        # Update gate: determines how much of the candidate ṽ_t enters v_t.
        self.W_wz = nn.Linear(input_dim,  hidden_dim)
        self.W_vz = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # r_t = σ(W^S_{wr} ι̃^w_t + W^S_{vr} v_{t-1} + b^S_r)
        # Reset/forget gate: scales v_{t-1} in the candidate and a_{t-1} in the
        # ability memory update.
        self.W_wr = nn.Linear(input_dim,  hidden_dim)
        self.W_vr = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # ṽ_t = tanh(W^S_{wv} ι̃^w_t + W^S_{vv} [r_t * v_{t-1}] + b^S_v)
        # Candidate hidden state: proposed new ability given the current interaction.
        self.W_wv = nn.Linear(input_dim,  hidden_dim)
        self.W_vv = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # a_t = r_t * a_{t-1} + z_t * tanh(W^S_{wa} ι̃^w_t + W^S_{va} v_{t-1} + b^S_a)
        # Ability memory cell state update — the tanh branch input/recurrent weights.
        self.W_wa = nn.Linear(input_dim,  hidden_dim)
        self.W_va = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # ── Residual output projection (Eq. 10) ─────────────────────────────
        # ι^w_t = Linear(Concat(qa_t, v_t))
        # Projects [d_a + hidden_dim] → hidden_dim.
        # Labelled "optional" in the paper; included here for expressivity.
        self.output_linear = nn.Linear(d_a + hidden_dim, hidden_dim)

    def forward(
        self,
        q_t: torch.Tensor,
        qa_t: torch.Tensor,
        q_hat: torch.Tensor,
        rho_t: torch.Tensor,
        v_prev: torch.Tensor,
        a_prev: torch.Tensor,
    ):
        """
        Execute one AMP step for time step t (Eq. 7–10).

        Args:
            q_t:    Question embedding at t (output of MultiFeatureEmbedding). Shape: [B, d_q]
            qa_t:   Interaction activity embedding at t (output of MFE).       Shape: [B, d_a]
            q_hat:  Pre-trained question ID embedding q̂_t = Prembed(qid)       Shape: [B, d_q]
                    (the second return value of MultiFeatureEmbedding, Eq. 3).
                    Passed here as the `qid` term in Eq. 8, providing an
                    unentangled question-identity channel to the AMP gates.
            rho_t:  Raw (unmasked) selective perception weights ρ_t (SP-ATT).  Shape: [B, N, 1]
                    Squeezed to [B, N] internally before concatenation.
            v_prev: Previous AMP output hidden state v_{t-1}.                 Shape: [B, hidden_dim]
                    Initialise to zeros before the first time step.
            a_prev: Previous ability memory cell state a_{t-1}.               Shape: [B, hidden_dim]
                    Initialise to zeros before the first time step.

        Returns:
            iota_w_t: Ability representation ι^w_t forwarded to KMP (Eq. 10). Shape: [B, hidden_dim]
            v_t:      Updated output hidden state — pass as v_prev next step.  Shape: [B, hidden_dim]
            a_t:      Updated ability memory cell state — pass as a_prev next step. Shape: [B, hidden_dim]
        """

        # ── Eq. 8: Construct ι̃^w_t = Concat(q_t, qa_t, qid, ρ_t) ────────────
        # q_hat is q̂_t = Prembed(qid) from MultiFeatureEmbedding (Eq. 3),
        # reused here as the explicit qid channel in Eq. 8 so that AMP's
        # gating mechanisms can attend to question identity independently of
        # the entangled semantic features in q_t = q̃_t ⊕ q̂_t.

        # ρ_t from SP-ATT has shape [B, N, 1]; squeeze last dim for concatenation.
        rho_flat = rho_t.squeeze(-1)                               # [B, N]

        # Concatenate all components along the feature dimension.
        # It is worth noting that the paper specifies providing qid rather than q̂_t in Eq. 8, but since q̂_t is the d_q-dimensional Prembed output for qid,
        # we can reuse it directly here without introducing a new embedding layer, ensuring the AMP gates receive a clean question-identity signal.
        iota_w_tilde = torch.cat(
            [q_t, qa_t, q_hat, rho_flat], dim=-1
        )                                                          # [B, input_dim]

        # ── Eq. 9: Modified recurrent update ─────────────────────────────────

        # z_t = σ(W^S_{wz} ι̃^w_t + W^S_{vz} v_{t-1} + b^S_z)
        # Update gate: z_t ∈ (0, 1)^{hidden_dim}.
        # A value near 1 means the new candidate ṽ_t dominates; near 0 means
        # the accumulated ability memory a_{t-1} is carried over unchanged.
        z_t = torch.sigmoid(
            self.W_wz(iota_w_tilde) + self.W_vz(v_prev)
        )                                                          # [B, hidden_dim]

        # r_t = σ(W^S_{wr} ι̃^w_t + W^S_{vr} v_{t-1} + b^S_r)
        # Reset/forget gate: r_t ∈ (0, 1)^{hidden_dim}.
        # Near 0: suppresses v_{t-1} in the candidate ṽ_t (GRU reset role)
        #         and forgets a_{t-1} in the ability memory update (LSTM forget role).
        r_t = torch.sigmoid(
            self.W_wr(iota_w_tilde) + self.W_vr(v_prev)
        )                                                          # [B, hidden_dim]

        # ṽ_t = tanh(W^S_{wv} ι̃^w_t + W^S_{vv} [r_t * v_{t-1}] + b^S_v)
        # Candidate hidden state: proposed new ability representation given the
        # current interaction, with v_{t-1} selectively suppressed by r_t.
        v_tilde = torch.tanh(
            self.W_wv(iota_w_tilde) + self.W_vv(r_t * v_prev)
        )                                                          # [B, hidden_dim]

        # a_t = r_t * a_{t-1} + z_t * tanh(W^S_{wa} ι̃^w_t + W^S_{va} v_{t-1} + b^S_a)
        # Ability memory cell state: long-running accumulation of student ability,
        # modelled after an LSTM cell state.  r_t selectively forgets prior ability;
        # z_t gates how much new ability from the current step is incorporated.
        a_t = r_t * a_prev + z_t * torch.tanh(
            self.W_wa(iota_w_tilde) + self.W_va(v_prev)
        )                                                          # [B, hidden_dim]

        # Ψ_t = (1 − z_t) ⊗̃ a_{t-1}
        # "A vector with a minor normalised value" (paper, Section IV-C.2).
        # ⊗̃ denotes element-wise multiplication with broadcasting (equivalent to *
        # here as shapes match). Carries over the accumulated ability memory with
        # weight (1 − z_t), i.e. the portion not overwritten by the update gate.
        Psi_t = (1.0 - z_t) * a_prev                              # [B, hidden_dim]

        # v_t = Ψ_t + z_t ⊗̃ ṽ_t
        # Output hidden state: weighted sum of the carry-over ability memory (Ψ_t)
        # and the new candidate ṽ_t.  Note that a_{t-1} — not v_{t-1} — acts as
        # the "old state" here (via Ψ_t), which is the key structural difference
        # from a standard GRU and reflects the paper's hybrid GRU+LSTM design.
        v_t = Psi_t + z_t * v_tilde                               # [B, hidden_dim]

        # ── Eq. 10: ι^w_t = Linear(Concat(qa_t, v_t)) ───────────────────────
        # Residual technique: qa_t is re-concatenated with v_t before the linear
        # projection to "reduce the possible information loss of interaction
        # features qa_t" (paper, Section IV-C.2).
        iota_w_t = self.output_linear(
            torch.cat([qa_t, v_t], dim=-1)
        )                                                          # [B, hidden_dim]

        return iota_w_t, v_t, a_t
