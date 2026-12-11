"""
Multi-Feature Embedding module for XKT (Section IV-B, Equations 1–4).

Huang et al., "XKT: Toward Explainable Knowledge Tracing Model With Cognitive
Learning Theories for Questions of Multiple Knowledge Concepts",
IEEE TKDE, Vol. 36, No. 11, 2024.

This module handles all embedding logic for a single time step t, producing:
  - c^oe_t  : combined concept embedding       (Eq. 1) — internal, used to build q_t
  - q_t     : final question embedding          (Eq. 3) — primary input to SP and AMP
  - q̃_t    : FFN question embedding            (Eq. 3) — for item difficulty network
  - q̂_t    : pre-trained qid embedding         (Eq. 3) — for item difficulty network
  - qa_t    : interaction activity embedding    (Eq. 4) — input to AMP (Eq. 8)

Design note — N vs N':
  The paper distinguishes two concept vocabs (Eq. 1):
    • N  : number of original knowledge concepts  (used for M^c, c^m_t, MIRT)
    • N' : number of unique concept *combinations* (N' > N), obtained by treating
           each unique multi-concept annotation on a question as a single new concept,
           following the DKT indexing convention.
  N' must be counted from your dataset (e.g. the number of distinct concept-set
  signatures across all questions). If every question has a unique concept set,
  N' ≤ num_questions.

Design note — attribute features (e_t):
  The paper's e_t (Eq. 2) can include categorical and scalar features such as
  average response time (RT), question type (QT), and correctness rate (CR).
  Embedding/normalising these is dataset-specific, so this module expects a
  *pre-processed* attribute tensor of fixed dimension attr_dim rather than
  performing the embedding internally. Set attr_dim=0 if no attributes are used.
"""

import torch
import torch.nn as nn


class MultiFeatureEmbedding(nn.Module):
    """
    Multi-Feature Embedding — XKT feature extraction component (Eq. 1–4).

    Operates on a single time step t within the XKT recurrent loop. Given the
    question ID, the combined concept index, the student's response, and
    optional pre-processed attribute features, this module produces the
    question embedding q_t and the interaction activity embedding qa_t that
    feed into the Cognition Processing Network.

    ── Knowledge Concept Embeddings (Eq. 1) ────────────────────────────────
    The multi-hot c^m_t ∈ {0,1}^N (over the N original concepts) is NOT
    produced here — it is a data-level feature that must be provided directly
    to SelectivePerception and the MIRT predictor.  This module handles the
    *combined* concept c^o_t (the concept-set index, vocab size N'), embedding
    it into c^oe_t ∈ R^{d_c}.

    ── Question Embeddings (Eq. 3) ─────────────────────────────────────────
        c^oe_t = Embed(c^o_t, d_c)                            ← concept combo
        q̃_t   = FFN(Cat(e_t, c^oe_t), d_q)                  ← attr + concept
        q̂_t   = Prembed(qid)                                 ← pre-trained qid
        q_t    = q̃_t ⊕ q̂_t                                  ← final (add)

    The ⊕ is element-wise addition with broadcasting (per paper notation).
    Both q̃_t and q̂_t have dimension d_q.

    ── Interaction Activity Embeddings (Eq. 4) ─────────────────────────────
        qa_t_idx  = Toint(c^o_t) + N' × r_t                  ← unique pair index
        qã_t      = Embed(qa_t_idx, d_a)                      ← pair embedding
        qa_t      = qã_t ⊕ Embed(qid, 1)                     ← + scalar qid bias

    The Embed(qid, 1) is a learnable 1-dimensional embedding added via
    broadcasting to shift qa_t per question, allowing the model to distinguish
    questions that share the same concept combination.
    """

    def __init__(
        self,
        num_questions: int,
        num_concept_combos: int,
        d_q: int,
        d_c: int,
        d_a: int,
        attr_dim: int = 0,
    ) -> None:
        """
        Args:
            num_questions:      M — total number of questions in the dataset.
            num_concept_combos: N' — number of unique concept combinations.
                                Count from your dataset: the number of distinct
                                multi-concept annotations across all questions.
                                Using num_questions as an upper bound is safe.
            d_q:                Question embedding dimension          (d_q in paper;
                                the paper uses d_q = 64 in experiments).
            d_c:                Concept combination embedding dim     (d_c in paper;
                                the paper uses d_c = d_q = 64).
            d_a:                Interaction activity embedding dim    (d_a in paper;
                                128 in experiments).
            attr_dim:           Total dimension of pre-processed attribute features
                                e_t (Eq. 2). Features such as response time (RT),
                                question type (QT), and correctness rate (CR) should
                                already be embedded / normalised before being passed
                                to this module. Set to 0 for no attribute features.
        """
        super().__init__()

        self.num_concept_combos = num_concept_combos
        self.d_q = d_q

        # ── Knowledge Concept Embeddings (Eq. 3) ────────────────────────────
        # Eq. 3: c^oe_t = Embed(c^o_t, d_c)
        # Maps the integer concept-combination index to a d_c-dimensional vector.
        # Vocab size is N' (unique concept combos), not N (original concepts).
        self.co_embed = nn.Embedding(num_concept_combos, d_c) # [N', d_c]

        # ── Question Embeddings (Eq. 3) ──────────────────────────────────────
        # Eq. 3: q̃_t = FFN(Cat(e_t, c^oe_t), d_q)
        # Projects the concatenation of attribute features and the concept
        # embedding into the d_q-dimensional question embedding space.
        # The paper specifies a feed-forward network; we use a 2-layer MLP
        # with ReLU, which is standard when the depth is unspecified. TODO: Verify
        ffn_input_dim = attr_dim + d_c  # equals d_c when attr_dim = 0
        self.qt_ffn = nn.Sequential(
            nn.Linear(ffn_input_dim, d_q),
            #nn.ReLU(),
            #nn.LayerNorm(d_q), # LayerNorm is common in transformer-style FFNs, and the paper's use of "FFN" suggests this style. TODO: Verify if this is appropriate.
            nn.ReLU(),
            nn.Linear(d_q, d_q),
        )

        # Eq. 3: q̂_t = Prembed(qid)
        # Pre-trained question ID embedding (Prembed), following the technique
        # in Liu et al. [65] (IJCAI 2021): question embeddings are first
        # pre-trained (e.g., via BERT on question text), then fine-tuned during
        # XKT training. By default requires_grad=True (fine-tuning enabled).
        # Call load_pretrained_qid_embedding() to initialise with external weights.
        self.qid_prembed = nn.Embedding(num_questions, d_q) # [M, d_q]

        # ── Interaction Activity Embeddings (Eq. 4) ──────────────────────────
        # Eq. 4: qã_t = Embed(qa_t, d_a)
        # Vocab size is 2 * N': one entry per (concept_combo, response) pair,
        # where response ∈ {0, 1}.  Indices are: co_idx + N' * r_t.
        self.qa_embed = nn.Embedding(2 * num_concept_combos, d_a) # [2 * N', d_a]

        # Eq. 4: Embed(qid, 1) — scalar question ID bias.
        # A 1-dimensional embedding added (via broadcasting) to qa_t, letting
        # the model distinguish questions that share the same concept combination.
        self.qid_scalar_embed = nn.Embedding(num_questions, 1) # [M, 1]

    # ── Utility ─────────────────────────────────────────────────────────────────

    def load_pretrained_qid_embedding(
        self, weights: torch.Tensor, freeze: bool = False
    ) -> None:
        """
        Initialise the pre-trained question ID embedding (Prembed, Eq. 3).

        The paper recommends pre-training question embeddings (e.g., from BERT
        applied to question text) and using them here with optional fine-tuning.

        Args:
            weights: Pre-trained weight tensor.  Shape: [num_questions, d_q].
            freeze:  If True, the embedding is not updated during training.
                     The paper suggests slight fine-tuning, so defaults to False.
        """
        expected = (self.qid_prembed.num_embeddings, self.d_q)
        if tuple(weights.shape) != expected:
            raise ValueError(
                f"Prembed weights shape mismatch: expected {expected}, "
                f"got {tuple(weights.shape)}"
            )
        self.qid_prembed.weight = nn.Parameter(weights, requires_grad=not freeze)

    # ── Forward ─────────────────────────────────────────────────────────────────

    def forward(
        self,
        q_id: torch.Tensor,
        co_idx: torch.Tensor,
        response: torch.Tensor,
        e_t: torch.Tensor = None,
    ):
        """
        Compute all embeddings for a single time step t. Batch dimension is B.

        Args:
            q_id:     Question IDs at time t.                    Shape: [B]
            co_idx:   Combined concept index (integer).          Shape: [B]
                      This is Toint(c^o_t) — the integer index of the unique
                      concept-set annotation for the current question.
                      Precompute for your dataset: assign each unique combination
                      of concept IDs a sequential integer label, then look up.
            response: Student's binary response r_t ∈ {0, 1}.   Shape: [B]
            e_t:      Pre-processed attribute features (Eq. 2).  Shape: [B, attr_dim]
                      Include already-embedded/normalised features such as RT,
                      QT, CR. Pass None (or omit) when attr_dim=0.

        Returns:
            q_t:     Final question embedding q_t = q̃_t ⊕ q̂_t. Shape: [B, d_q]
                     Primary input to Selective Perception and AMP (Eq. 5, 8).
            q_tilde: FFN question embedding q̃_t.                 Shape: [B, d_q]
                     Needed separately for the item difficulty network (Eq. 17).
            q_hat:   Pre-trained qid embedding q̂_t.              Shape: [B, d_q]
                     Needed separately for the item difficulty network (Eq. 17).
            qa_t:    Interaction activity embedding.              Shape: [B, d_a]
                     Concatenated into ι̃^w_t for AMP (Eq. 8).
        """
        # ────────────────────────────── Question Embeddings (Eq. 3) ─────────────────────────────────────────
        
        # ── Eq. 3: c^oe_t = Embed(c^o_t, d_c) ──────────────────────────────
        # Look up the embedding for the concept combination at this time step.
        # Note, while the paper uses c^o_t rather than and idx, due to how embeddings work,
        # this is mathematically equivalent to looking up the idx and treating it as c^o_t.
        # The paper's notation is more intuitive for describing the concept combo, but the idx is more practical for implementation.
        c_oe = self.co_embed(co_idx)                              # [B, d_c]

        # ── Eq. 3: q̃_t = FFN(Cat(e_t, c^oe_t), d_q) ───────────────────────
        # Concatenate attribute features and concept embedding, then project.
        # When no attribute features are available, the FFN input is just c_oe.
        if e_t is not None:
            ffn_input = torch.cat([e_t, c_oe], dim=-1)            # [B, attr_dim + d_c]
        else:
            ffn_input = c_oe                                       # [B, d_c]
        q_tilde = self.qt_ffn(ffn_input)                          # [B, d_q]

        # ── Eq. 3: q̂_t = Prembed(qid) ───────────────────────────────────────
        # Look up the (optionally pre-trained) question ID embedding.
        # This captures question-specific semantics not encoded by concept labels.
        q_hat = self.qid_prembed(q_id)                            # [B, d_q]

        # ── Eq. 3: q_t = q̃_t ⊕ q̂_t ─────────────────────────────────────────
        # Element-wise addition (⊕ with broadcasting property per paper, Eq. 3).
        q_t = q_tilde + q_hat                                     # [B, d_q]
        
        # ────────────────────────────── Interaction Activity Embeddings (Eq. 4) ─────────────────────────────────────────

        # ── Eq. 4: qa_t_idx = Toint(c^o_t) + N' × r_t ──────────────────────
        # Construct a unique integer index for each (concept_combo, response) pair.
        # response is cast to long to ensure safe integer arithmetic.
        qa_idx = co_idx + self.num_concept_combos * response.long()  # [B]

        # ── Eq. 4: qã_t = Embed(qa_t, d_a) ─────────────────────────────────
        # Embed the (concept_combo, response) pair.
        qa_tilde = self.qa_embed(qa_idx)                          # [B, d_a]

        # ── Eq. 4: qa_t = qã_t ⊕ Embed(qid, 1) ─────────────────────────────
        # Add a scalar qid embedding via broadcasting (Embed(qid, 1) → [B, 1]).
        # This allows the model to distinguish questions sharing the same concept
        # combination, contributing a per-question offset to the interaction embedding.
        qa_t = qa_tilde + self.qid_scalar_embed(q_id)            # [B, d_a]

        return q_t, q_tilde, q_hat, qa_t
