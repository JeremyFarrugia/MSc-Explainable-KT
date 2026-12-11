"""
PEBG: Pre-training Embeddings via Bipartite Graph
==================================================
Second preprocessing layer for the XKT pipeline.

Reference
---------
Liu, Y., Yang, Y., Chen, X., Shen, J., Zhang, H., & Yu, Y. (2020).
"Improving Knowledge Tracing via Pre-training Question Embeddings."
Proceedings of the 29th International Joint Conference on Artificial
Intelligence (IJCAI-20), pp. 1556-1562.

Role in XKT
-----------
XKT's Multi-Feature Embedding component (Section IV-B, Eq. 3) uses:

    q̂_t = Prembed(qid)

where Prembed is the technique from the PEBG paper [XKT ref. 65]. Rather
than learning question embeddings from scratch during XKT training (which
suffers from interaction sparsity), PEBG pre-trains rich question
representations offline by exploiting:

    1. The explicit question-skill bipartite graph (who tests what).
    2. Implicit question similarity (questions sharing common skills).
    3. Implicit skill similarity (skills shared by common questions).
    4. Question difficulty (avg. correct rate computed during step 1).

These four signals are combined via a joint loss (PEBG paper Eq. 17):

    min λ(L1 + L2 + L3) + (1 − λ) L4

where:
    L1 = cross-entropy for explicit question-skill edges      (Eq. 2)
    L2 = cross-entropy for implicit question-question edges   (Eq. 7)
    L3 = cross-entropy for implicit skill-skill edges         (Eq. 8)
    L4 = MSE for question difficulty regression               (Eq. 16)

Usage (from the repo root)
--------------------------
    python -m preprocessing.run_pebg \
        --processed  processed/ \
        --output     processed/pebg_embeddings.pt \
        --epochs     30 \
        --dim-v      64 \
        --dim-e      128

Outputs
-------
    pebg_embeddings.pt — a dict saved with torch.save:
        {
          "question_embeddings": Tensor[Q, dim_e],   # Prembed lookup table
          "question_id_to_idx":  dict[str, int],     # maps original qid → row
          "dim_v":               int,
          "dim_e":               int,
        }

    The question_embeddings tensor is indexed by the *dense* question_id
    integers written to questions.csv by DatasetProcessor, so it can be loaded
    directly into nn.Embedding (or used as a fixed lookup) inside MFE.

Design decisions
----------------
* L1 uses all (question, skill) pairs from the kc_combos / questions tables.
  kc_combos.csv stores each unique frozenset of kc_ids; questions.csv maps
  each question_id to its co_idx, from which we reconstruct the R matrix.
* L2 / L3 adjacency matrices (R^Q, R^S) are derived from R by matrix
  multiplication (R @ R^T > 0 → shared neighbour), computed once at startup
  and stored as dense boolean tensors.  For very large datasets a sparse
  representation would be more memory-efficient; that optimisation is left
  for future work.
* Attribute features (f_i) follow PEBG Section 4.1:
  - avg_response_time_ms  (scalar; normalised to [0,1])
  - question_type         (one-hot encoded; matches original 'answer_type' field)
  avg_correct is used ONLY as the difficulty regression target (L4), not as
  an input feature.  Using it as both input and target creates a trivial
  shortcut that prevents meaningful representation learning.
* The product layer follows PEBG Eqs. 10-15 exactly, using vector inner-
  products for pairwise interactions.
* Dropout (p=0.5) is applied to the product layer output as in the paper's
  implementation (Section 5.3).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

class PEBGData:
    """
    Loads and pre-computes all structures needed for PEBG training from the
    four CSV tables produced by DatasetProcessor (step 1).

    Attributes
    ----------
    num_questions   : Q — total number of questions (dense re-indexed)
    num_skills      : |S| — total number of KC nodes (kc_ids)
    R               : Tensor[Q, |S|], bool  — explicit adjacency matrix
                      R[i, j] = 1 iff question i is annotated with skill j
                      (PEBG paper Section 3, Definition 1)
    R_Q             : Tensor[Q, Q], bool  — question similarity matrix
                      R_Q[i, j] = 1 iff questions i and j share ≥1 skill
                      (PEBG paper Eq. 3)
    R_S             : Tensor[|S|, |S|], bool — skill similarity matrix
                      R_S[i, j] = 1 iff skills i and j share ≥1 question
                      (PEBG paper Eq. 4)
    difficulties    : Tensor[Q]  — d_i ∈ [0,1] for each question
                      Defined as avg_correct from questions.csv
                      (PEBG paper Section 3, Definition 3)
    attr_features   : Tensor[Q, num_attrs]  — normalised attribute features
                      f_i = [avg_response_time_ms_normalised, question_type_one_hot...]
                      Matches original PEBG: response time + answer_type one-hot.
                      avg_correct is intentionally excluded — it is ONLY used as
                      the difficulty regression target (L4), not as an input.
                      (PEBG paper Section 4.1)
    skill_neighbors : list[list[int]]  — for each question, sorted list of
                      skill indices it is connected to (used for s' in Eq. 9)
    """

    def __init__(
        self,
        processed_dir: str | Path,
        train_logs: Optional[pd.DataFrame] = None,
    ) -> None:
        processed_dir = Path(processed_dir)

        logger.info("Loading preprocessed tables from %s", processed_dir)
        questions_df = pd.read_csv(processed_dir / "questions.csv")
        kcs_df       = pd.read_csv(processed_dir / "kcs.csv")
        kc_combos_df = pd.read_csv(processed_dir / "kc_combos.csv")

        # ── Override per-question stats with train-only statistics ────────────
        # When train_logs is provided (a student_logs.csv filtered to train
        # students), avg_correct and avg_response_time_ms are recomputed from
        # those rows only.  This prevents val/test student responses from
        # leaking into PEBG's difficulty regression target (L4) and attribute
        # features, which would otherwise give the embeddings implicit
        # knowledge of how hard questions are for held-out students.
        # Questions unseen in training fall back to 0.5 / 0.0 respectively.
        if train_logs is not None:
            logger.info("Overriding question stats with train-student-only statistics…")
            train_logs = train_logs.copy()
            train_logs.loc[train_logs["response_time_ms"] <= 0, "response_time_ms"] = np.nan
            train_stats = (
                train_logs
                .groupby("question_id")
                .agg(
                    avg_correct=("correct", "mean"),
                    avg_response_time_ms=("response_time_ms", "mean"),
                )
                .reset_index()
            )
            questions_df = (
                questions_df
                .drop(columns=["avg_correct", "avg_response_time_ms"])
                .merge(train_stats, on="question_id", how="left")
            )
            questions_df["avg_correct"] = questions_df["avg_correct"].fillna(0.5)
            questions_df["avg_response_time_ms"] = questions_df["avg_response_time_ms"].fillna(0.0)
            logger.info(
                "  %d/%d questions observed by train students",
                train_stats["question_id"].nunique(), len(questions_df),
            )

        self.num_questions = len(questions_df)
        self.num_skills    = len(kcs_df)

        logger.info(
            "  Q=%d questions, |S|=%d skills", self.num_questions, self.num_skills
        )

        # ── Build kc_id → skill matrix index (contiguous 0..|S|-1) ──────────
        # kcs.csv stores kc_id (dense integer) already; use it directly.
        kc_id_to_idx: dict[int, int] = {
            int(row["kc_id"]): int(row["kc_id"])
            for _, row in kcs_df.iterrows()
        }

        # ── Build co_idx → frozenset of kc_ids ───────────────────────────────
        # kc_combos.csv: columns [co_idx, kc_ids] where kc_ids is a pipe-
        # separated string of kc_ids, e.g. "3|7|12".
        co_idx_to_kcs: dict[int, frozenset[int]] = {}
        for _, row in kc_combos_df.iterrows():
            co_idx = int(row["co_idx"])
            raw    = str(row["kc_ids"])
            if raw.strip() == "" or raw.strip() == "nan":
                co_idx_to_kcs[co_idx] = frozenset()
            else:
                co_idx_to_kcs[co_idx] = frozenset(int(k) for k in raw.split("|"))

        # ── Build explicit adjacency matrix R [Q, |S|] ───────────────────────
        # R[q, s] = 1 if question q is annotated with skill s.
        # This is the bipartite graph G = (Q, S, R) from PEBG Section 3.
        R = torch.zeros(self.num_questions, self.num_skills, dtype=torch.bool)
        self.skill_neighbors: list[list[int]] = [[] for _ in range(self.num_questions)]

        for _, row in questions_df.iterrows():
            q_idx  = int(row["question_id"])   # already dense from DatasetProcessor
            co_idx = int(row["co_idx"])
            for kc_id in co_idx_to_kcs.get(co_idx, frozenset()):
                s_idx = kc_id_to_idx.get(kc_id)
                if s_idx is not None and s_idx < self.num_skills:
                    R[q_idx, s_idx] = True
                    self.skill_neighbors[q_idx].append(s_idx)

        # Sort neighbour lists for determinism.
        for i in range(self.num_questions):
            self.skill_neighbors[i] = sorted(set(self.skill_neighbors[i]))

        self.R = R  # [Q, |S|]

        # ── Implicit question similarity R^Q [Q, Q] ───────────────────────────
        # R^Q[i, j] = 1 iff Γ_Q(i) ∩ Γ_Q(j) ≠ ∅,
        # i.e. questions i and j share at least one skill neighbour.
        # Computed as (R @ R^T) > 0  (PEBG Eq. 3).
        # We use float16 for the intermediate matmul to limit memory, then
        # cast back to bool.
        logger.info("Building implicit question similarity matrix R^Q [%d, %d]…",
                    self.num_questions, self.num_questions)
        R_float = R.float()
        self.R_Q: torch.Tensor = (R_float @ R_float.T) > 0   # [Q, Q]

        # ── Implicit skill similarity R^S [|S|, |S|] ──────────────────────────
        # R^S[i, j] = 1 iff Γ_S(i) ∩ Γ_S(j) ≠ ∅,
        # i.e. skills i and j are both annotated on at least one common question.
        # Computed as (R^T @ R) > 0  (PEBG Eq. 4).
        logger.info("Building implicit skill similarity matrix R^S [%d, %d]…",
                    self.num_skills, self.num_skills)
        self.R_S: torch.Tensor = (R_float.T @ R_float) > 0   # [|S|, |S|]

        # ── Question difficulty d_i (PEBG Section 3, Definition 3) ───────────
        # Defined as the ratio of correctly answered interactions,
        # pre-computed in questions.csv by DatasetProcessor.
        difficulties = torch.tensor(
            questions_df["avg_correct"].fillna(0.5).values, dtype=torch.float32
        )  # [Q]
        self.difficulties = difficulties

        # ── Attribute features f_i (PEBG Section 4.1) ────────────────────────
        # Original PEBG uses: [ms_first_response_normalised, answer_type_one_hot]
        # avg_correct is ONLY the difficulty target (L4), NOT an input feature.
        # Using it as both input and target would create a trivial shortcut.
        #
        # Response times are log-normally distributed (consistent with the
        # observed student-level distribution), so we apply log1p first to
        # make the feature roughly Gaussian, then z-score normalise.
        # log1p is used instead of log to handle fillna(0.0) safely (log(0)
        # would produce -inf).  This gives the network a better-conditioned
        # input than min-max normalising the raw (heavily right-skewed) values.
        avg_rt = questions_df["avg_response_time_ms"].fillna(0.0).clip(lower=0.0).values
        avg_rt_log = np.log1p(avg_rt)                          # log(1 + t_ms)
        rt_mean    = float(avg_rt_log.mean())
        rt_std     = float(avg_rt_log.std())
        rt_std     = rt_std if rt_std > 0 else 1.0
        avg_rt_norm = (avg_rt_log - rt_mean) / rt_std         # z-score normalised

        # Question-type one-hot (matches original PEBG 'answer_type' feature).
        q_types      = questions_df["question_type"].fillna("unknown").astype(str).tolist()
        unique_types = sorted(set(q_types))
        type_to_idx  = {t: i for i, t in enumerate(unique_types)}
        n_types      = len(unique_types)
        type_indices = torch.tensor([type_to_idx[t] for t in q_types], dtype=torch.long)
        type_onehot  = torch.zeros(len(q_types), n_types, dtype=torch.float32)
        type_onehot.scatter_(1, type_indices.unsqueeze(1), 1.0)

        avg_rt_tensor      = torch.tensor(avg_rt_norm, dtype=torch.float32).unsqueeze(1)
        self.attr_features = torch.cat([avg_rt_tensor, type_onehot], dim=1)  # [Q, 1+n_types]
        self.num_attrs     = self.attr_features.shape[1]

        logger.info(
            "  Attribute features: response_time + %d question-type one-hot (%s) = %d dims",
            n_types,
            ", ".join(unique_types),
            self.num_attrs,
        )


# ---------------------------------------------------------------------------
# PEBG neural network
# ---------------------------------------------------------------------------

class ProductLayer(nn.Module):
    """
    Product layer from PEBG Section 4.3 / Eqs. 10-15.

    Given three input vectors (q, s', a) — each in R^{d_v} — the layer
    produces a d-dimensional embedding via:

        Z = (z1, z2, z3) ≜ (q, s', a)           Linear part (Eq. 10)
        P = [p_ij] ∈ R^{3×3},  p_ij = <z_i, z_j> Quadratic part (Eq. 11)
        l_z^(k) = W_z^(k) ⊙ Z  (Eq. 12)
        l_p^(k) = W_p^(k) ⊙ P  (Eq. 13)
              — simplified via θ^(k) s.t. W_p^(k) = θ^(k) θ^(k)^T (Eq. 14)
        e = ReLU(l_z + l_p + b) (Eq. 15)

    Parameters
    ----------
    d_v : int   — dimension of each input vector (question / skill / attr)
    d   : int   — output embedding dimension
    dropout_p : float — dropout probability (0.5 as in paper Section 5.3)
    """

    def __init__(self, d_v: int, d: int, dropout_p: float = 0.5) -> None:
        super().__init__()
        self.d_v = d_v
        self.d   = d

        # Linear part weights: W_z ∈ R^{d × 3 × d_v} (one weight per output
        # dim, per input slot, per input feature — Eq. 12).
        # We represent the ⊙-then-sum as a batched linear: W_z @ flatten(Z).
        # Eq. 12: l_z^(k) = Σ_i Σ_j (W_z^(k))_{ij} z_{ij}
        # This is equivalent to a single Linear(3 * d_v → d, bias=False).
        self.W_z = nn.Linear(3 * d_v, d, bias=False)

        # Quadratic part: θ ∈ R^{d × 3} — one 3-vector per output dimension.
        # W_p^(k) = θ^(k) θ^(k)^T  (Eq. 14, matrix factorisation to reduce
        # parameters from 3×3×d to 3×d).
        # Xavier uniform init (same as original TF Glorot default) — using
        # randn would give values ~14× larger than Xavier and make l_p dominate.
        self.theta = nn.Parameter(torch.empty(d, 3))
        nn.init.xavier_uniform_(self.theta)

        self.bias    = nn.Parameter(torch.zeros(d))
        self.dropout = nn.Dropout(p=dropout_p)

    def forward(
        self,
        q_vec: torch.Tensor,   # [B, d_v] — question vertex feature
        s_vec: torch.Tensor,   # [B, d_v] — average skill feature s' (Eq. 9)
        a_vec: torch.Tensor,   # [B, d_v] — mapped attribute feature
    ) -> torch.Tensor:
        """
        Returns
        -------
        e : Tensor[B, d] — question embedding before any loss head.
        """
        # ── Linear part l_z (Eq. 12) ────────────────────────────────────────
        # Z = concat(q, s', a)  ∈ R^{B, 3*d_v}
        Z = torch.cat([q_vec, s_vec, a_vec], dim=-1)   # [B, 3*d_v]
        l_z = self.W_z(Z)                               # [B, d]

        # ── Quadratic part l_p (Eqs. 11, 13, 14) ───────────────────────────
        # z_stack = [q, s', a]  ∈ R^{B, 3, d_v}
        z_stack = torch.stack([q_vec, s_vec, a_vec], dim=1)   # [B, 3, d_v]

        # Pairwise inner products: P[b, i, j] = <z_i, z_j>  ∈ R^{B, 3, 3}
        # P = z_stack @ z_stack^T  (batch matmul)
        P = torch.bmm(z_stack, z_stack.transpose(1, 2))       # [B, 3, 3]

        # l_p^(k) = Σ_{i,j} θ^(k)_i θ^(k)_j P_{ij}
        # = (θ^(k))^T P θ^(k)  for each k.
        # Batched: theta ∈ [d, 3], expand to [B, d, 3].
        theta = self.theta.unsqueeze(0).expand(len(q_vec), -1, -1)  # [B, d, 3]
        # theta_P = theta @ P  →  [B, d, 3]
        theta_P = torch.bmm(theta, P)                               # [B, d, 3]
        # l_p[k] = sum_j theta_P[k,j] * theta[k,j]
        l_p = (theta_P * theta).sum(dim=-1)                         # [B, d]

        # ── Final embedding (Eq. 15) ─────────────────────────────────────────
        e = F.relu(l_z + l_p + self.bias)   # [B, d]
        e = self.dropout(e)
        return e


class PEBGModel(nn.Module):
    """
    Full PEBG network (Liu et al., IJCAI-20).

    Components
    ----------
    Q_emb   : nn.Embedding[num_questions, d_v] — question vertex features
    S_emb   : nn.Embedding[num_skills, d_v]    — skill vertex features
    attr_fc : nn.Linear[num_attrs → d_v]       — attribute projection (w_a)
    product : ProductLayer                     — PNN product layer
    diff_fc : nn.Linear[d → 1]                — difficulty regression head

    Forward
    -------
    Given a batch of question indices and their associated skill-average
    vectors, returns the question embedding e and predicted difficulty d̂.

    Loss functions (PEBG Eqs. 2, 7, 8, 16)
    ----------------------------------------
    L1 — explicit question-skill cross-entropy   (computed by trainer)
    L2 — implicit question-question cross-entropy (computed by trainer)
    L3 — implicit skill-skill cross-entropy      (computed by trainer)
    L4 — difficulty MSE                           (computed by trainer)
    Joint: λ(L1 + L2 + L3) + (1−λ)L4             (PEBG Eq. 17)
    """

    def __init__(
        self,
        num_questions: int,
        num_skills: int,
        num_attrs: int,
        d_v: int = 64,
        d: int = 128,
        dropout_p: float = 0.5,
    ) -> None:
        super().__init__()

        # Vertex feature embeddings — randomly initialised and updated during
        # pre-training (PEBG Section 4.1: "equivalent to learning linear
        # mappings from one-hot encodings to continuous features").
        self.Q_emb = nn.Embedding(num_questions, d_v)
        self.S_emb = nn.Embedding(num_skills,    d_v)

        # Attribute projection: maps f_i ∈ R^{num_attrs} → a ∈ R^{d_v}
        # denoted w_a in PEBG Section 4.3.
        self.attr_fc = nn.Linear(num_attrs, d_v)

        # Product layer (PEBG Eqs. 10-15).
        self.product = ProductLayer(d_v, d, dropout_p)

        # Difficulty regression head: maps embedding e → d̂ ∈ R (PEBG Eq. 16).
        # w_d^T e + b_d
        self.diff_fc = nn.Linear(d, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """
        Xavier uniform initialisation as used in XKT (Section V-B):
            range = ±√(6 / (n_in + n_out))
        Applied to all linear layers and embedding tables.
        """
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.xavier_uniform_(module.weight)

    def forward(
        self,
        q_idx:   torch.Tensor,   # [B] — question indices
        s_prime: torch.Tensor,   # [B, d_v] — average skill feature (Eq. 9)
        attrs:   torch.Tensor,   # [B, num_attrs] — attribute features
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        e    : Tensor[B, d]  — question embedding (Prembed output)
        d_hat: Tensor[B]     — predicted difficulty (for L4)
        """
        q_vec = self.Q_emb(q_idx)          # [B, d_v]
        a_vec = self.attr_fc(attrs)         # [B, d_v]

        e     = self.product(q_vec, s_prime, a_vec)   # [B, d]
        d_hat = self.diff_fc(e).squeeze(-1)            # [B]
        return e, d_hat

    # NOTE: Embedding extraction is performed by PEBGTrainer.save(), which has
    # access to PEBGData and computes real s_prime and attrs for each question.


# ---------------------------------------------------------------------------
# Loss computation helpers
# ---------------------------------------------------------------------------

def _bce_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Binary cross-entropy on logits, numerically stable.

    Used for L1 (Eq. 2), L2 (Eq. 7), and L3 (Eq. 8).
    """
    return F.binary_cross_entropy_with_logits(pred, target.float())


def _compute_L1(
    Q_emb:   nn.Embedding,
    S_emb:   nn.Embedding,
    R:       torch.Tensor,   # [Q, |S|] bool
    device:  torch.device,
) -> torch.Tensor:
    """
    L1: cross-entropy for explicit question-skill relations (PEBG Eq. 2).

    r̂_{ij} = σ(q_i^T s_j)   (Eq. 1)
    L1 = Σ_i Σ_j BCE(r_{ij}, r̂_{ij})

    We compute over the full (Q × |S|) matrix at once.
    """
    q_vecs = Q_emb.weight                   # [Q, d_v]
    s_vecs = S_emb.weight                   # [|S|, d_v]
    # Logits: q @ s^T  ∈ R^{Q × |S|}  — positive so σ(logit) → 1 for edges
    logits = q_vecs @ s_vecs.T              # [Q, |S|]
    # Sigmoid left out as it is calculated inside the BCE loss for numerical stability. 
    # R is bool, so we cast it to float for the loss calculation.  R[i, j] = 1 for positive
    return _bce_loss(logits, R.to(device).float())


def _compute_L2(
    Q_emb:  nn.Embedding,
    R_Q:    torch.Tensor,   # [Q, Q] bool
    device: torch.device,
) -> torch.Tensor:
    """
    L2: cross-entropy for implicit question similarity (PEBG Eq. 7).

    r̂^q_{ij} = σ(q_i^T q_j)   (Eq. 5)
    L2 = Σ_i Σ_j BCE(r^q_{ij}, r̂^q_{ij})
    """
    q_vecs = Q_emb.weight                   # [Q, d_v]
    logits = q_vecs @ q_vecs.T              # [Q, Q]
    return _bce_loss(logits, R_Q.to(device).float())


def _compute_L3(
    S_emb:  nn.Embedding,
    R_S:    torch.Tensor,   # [|S|, |S|] bool
    device: torch.device,
) -> torch.Tensor:
    """
    L3: cross-entropy for implicit skill similarity (PEBG Eq. 8).

    r̂^s_{ij} = σ(s_i^T s_j)   (Eq. 6)
    L3 = Σ_i Σ_j BCE(r^s_{ij}, r̂^s_{ij})
    """
    s_vecs = S_emb.weight                   # [|S|, d_v]
    logits = s_vecs @ s_vecs.T              # [|S|, |S|]
    return _bce_loss(logits, R_S.to(device).float())


def _compute_s_prime(
    data:    PEBGData,
    S_emb:   nn.Embedding,
    q_idx:   torch.Tensor,   # [B]
) -> torch.Tensor:
    """
    Compute s' for a batch of questions (PEBG Eq. 9):

        s'_q = (1 / |C_q|) Σ_{s_j ∈ C_q} s_j

    where C_q is the set of skills related to question q.
    If a question has no skills, s' is set to zero.
    """
    d_v    = S_emb.embedding_dim
    device = S_emb.weight.device
    result = torch.zeros(len(q_idx), d_v, device=device)

    for batch_pos, q in enumerate(q_idx.tolist()):
        neighbors = data.skill_neighbors[q]
        if neighbors:
            idx     = torch.tensor(neighbors, dtype=torch.long, device=device)
            s_vecs  = S_emb(idx)              # [|C_q|, d_v]
            result[batch_pos] = s_vecs.mean(dim=0)

    return result   # [B, d_v]


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class PEBGTrainer:
    """
    Orchestrates PEBG pre-training.

    The full L1 / L2 / L3 are computed over the complete embedding matrices
    each epoch (they do not depend on batched difficulty targets), while L4
    is computed in mini-batches over questions with known difficulty values.

    Parameters
    ----------
    data        : PEBGData — pre-computed graph structures and attributes.
    d_v         : Dimension of vertex (question / skill) features (default 64).
    d           : Dimension of final question embeddings (default 128).
    lam         : λ — trade-off between graph and difficulty losses (default 0.5).
                  PEBG paper Section 5.3 sets λ=0.5.
    lr          : Learning rate (default 0.001, Adam as in paper Section 5.3).
    batch_size  : Mini-batch size for L4 (default 256 as in paper Section 5.3).
    dropout_p   : Dropout probability for the product layer (default 0.5).
    device      : torch.device to run on (auto-detected if None).
    """

    def __init__(
        self,
        data:       PEBGData,
        d_v:        int   = 64,
        d:          int   = 128,
        lam:        float = 0.5,
        lr:         float = 0.001,
        batch_size: int   = 256,
        dropout_p:  float = 0.5,
        device:     Optional[torch.device] = None,
    ) -> None:
        self.data       = data
        self.lam        = lam
        self.batch_size = batch_size

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        logger.info("PEBG training on device: %s", device)

        self.model = PEBGModel(
            num_questions=data.num_questions,
            num_skills=data.num_skills,
            num_attrs=data.num_attrs,
            d_v=d_v,
            d=d,
            dropout_p=dropout_p,
        ).to(device)

        self.optimizer = Adam(self.model.parameters(), lr=lr)

        # Move static graph tensors to device once.
        self._R   = data.R.to(device)
        self._R_Q = data.R_Q.to(device)
        self._R_S = data.R_S.to(device)
        self._difficulties  = data.difficulties.to(device)
        self._attr_features = data.attr_features.to(device)

        # Precompute all question indices for L4 mini-batching.
        self._all_q_idx = torch.arange(
            data.num_questions, dtype=torch.long, device=device
        )

    def train(self, epochs: int = 30) -> None:
        """
        Run the joint PEBG optimisation (Eq. 17) for `epochs` epochs.

        Each epoch:
            1. Compute L1 + L2 + L3 on the full embedding matrices.
            2. Compute L4 in mini-batches (question difficulty regression).
            3. Gradient step on the combined loss.
        """
        logger.info(
            "Starting PEBG training: %d epochs, λ=%.2f", epochs, self.lam
        )
        for epoch in range(1, epochs + 1):
            self.model.train()

            # ── Step 1: Graph losses (L1 + L2 + L3, full-batch) ─────────────
            # These are computed over all embedding rows simultaneously —
            # no mini-batching needed because we only interact weight matrices.
            L1 = _compute_L1(self.model.Q_emb, self.model.S_emb,
                              self._R, self.device)
            L2 = _compute_L2(self.model.Q_emb, self._R_Q, self.device)
            L3 = _compute_L3(self.model.S_emb, self._R_S, self.device)
            graph_loss = L1 + L2 + L3   # combined graph constraints

            # ── Step 2: Difficulty loss (L4, mini-batched) ───────────────────
            # PEBG Eq. 16: L4 = Σ_i (d_i − d̂_i)^2
            # Mini-batching reduces peak memory for large Q.
            perm     = torch.randperm(self.data.num_questions, device=self.device)
            L4_total = torch.tensor(0.0, device=self.device)

            for start in range(0, self.data.num_questions, self.batch_size):
                batch_idx  = perm[start : start + self.batch_size]   # [B]
                batch_diff = self._difficulties[batch_idx]            # [B]
                batch_attr = self._attr_features[batch_idx]           # [B, num_attrs]
                s_prime    = _compute_s_prime(
                    self.data, self.model.S_emb, batch_idx
                )

                _, d_hat = self.model(batch_idx, s_prime, batch_attr)
                L4_total = L4_total + F.mse_loss(d_hat, batch_diff, reduction="sum")

            # Normalise L4 to per-question MSE so its scale matches the BCE
            # losses regardless of dataset size.
            L4 = L4_total / self.data.num_questions

            # ── Step 3: Joint loss (PEBG Eq. 17) ────────────────────────────
            # min_{Q, S, θ} λ(L1 + L2 + L3) + (1 − λ) L4
            loss = self.lam * graph_loss + (1.0 - self.lam) * L4

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            if epoch % max(1, epochs // 10) == 0 or epoch == 1:
                logger.info(
                    "Epoch %3d/%d  loss=%.4f  L1=%.4f  L2=%.4f  L3=%.4f  L4=%.4f",
                    epoch, epochs, loss.item(),
                    L1.item(), L2.item(), L3.item(), L4.item(),
                )

        logger.info("PEBG training complete.")

    def save(self, output_path: str | Path, dataset: str = "assist2009") -> None:
        """
        Extract the trained question embeddings and save them to disk.

        The saved dict contains:
            "question_embeddings" : Tensor[Q, d] — Prembed lookup table
                                    Row i is the embedding for question_id i.
            "dim_v"               : int — vertex feature dimension
            "dim_e"               : int — embedding (output) dimension
            "num_questions"       : int
            "num_skills"          : int

        This file is loaded by MultiFeatureEmbedding as the Prembed weight
        matrix (XKT Eq. 3:  q̂_t = Prembed(qid)).
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Extract embeddings using the REAL skill neighbourhood (s_prime) and
        # actual attribute features — not zeros.  Matches original PEBG which
        # feeds the full pro_skill_targets and diff_feat at inference time.
        self.model.eval()
        all_q_idx = torch.arange(
            self.data.num_questions, dtype=torch.long, device=self.device
        )
        embeddings_list: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, self.data.num_questions, self.batch_size):
                end        = min(start + self.batch_size, self.data.num_questions)
                batch_idx  = all_q_idx[start:end]
                batch_attr = self._attr_features[start:end]
                s_prime    = _compute_s_prime(
                    self.data, self.model.S_emb, batch_idx
                )
                e, _ = self.model(batch_idx, s_prime, batch_attr)
                embeddings_list.append(e.cpu())
        embeddings = torch.cat(embeddings_list, dim=0)   # [Q, d]

        payload = {
            "dataset":             dataset,
            "question_embeddings": embeddings,
            "dim_v":               self.model.Q_emb.embedding_dim,
            "dim_e":               self.model.product.d,
            "num_questions":       self.data.num_questions,
            "num_skills":          self.data.num_skills,
        }
        torch.save(payload, output_path)
        logger.info(
            "Saved PEBG embeddings [%d × %d] to %s",
            embeddings.shape[0], embeddings.shape[1], output_path,
        )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def run_pebg(
    processed_dir: str | Path,
    output_path:   str | Path,
    epochs:        int   = 30,
    d_v:           int   = 64,
    d:             int   = 128,
    lam:           float = 0.5,
    lr:            float = 0.001,
    batch_size:    int   = 256,
    dropout_p:     float = 0.5,
    device:        Optional[torch.device] = None,
    train_logs:    Optional[pd.DataFrame] = None,
    dataset:       str = "assist2009",
) -> None:
    """
    Full PEBG pipeline: load → build graph → train → save.

    This is the top-level entry point called by ``run_pebg.py``.

    Args
    ----
    processed_dir : Directory containing the four CSVs from DatasetProcessor.
    output_path   : Path to write the output .pt file.
    epochs        : Training epochs (paper uses ~30 for convergence).
    d_v           : Vertex feature dimension (paper default: 64).
    d             : Question embedding dimension (paper default: 128).
    lam           : Graph vs. difficulty loss weight λ (paper default: 0.5).
    lr            : Adam learning rate (paper default: 0.001).
    batch_size    : Mini-batch size for L4 (paper default: 256).
    dropout_p     : Product-layer dropout (paper default: 0.5).
    device        : Override compute device (auto if None).
    train_logs    : Optional student_logs DataFrame filtered to train students
                    only.  When provided, per-question avg_correct and
                    avg_response_time_ms are recomputed from these rows so that
                    val/test student data does not leak into the embeddings.
    """
    data    = PEBGData(processed_dir, train_logs=train_logs)
    trainer = PEBGTrainer(
        data=data,
        d_v=d_v,
        d=d,
        lam=lam,
        lr=lr,
        batch_size=batch_size,
        dropout_p=dropout_p,
        device=device,
    )
    trainer.train(epochs=epochs)
    trainer.save(output_path, dataset=dataset)
