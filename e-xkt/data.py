"""
XKT Data Pipeline
=================
Loads the four preprocessed tables produced by DatasetProcessor and packages
student interaction sequences into PyTorch DataLoaders for XKT training.

Each sample is one student's full history (tail-truncated to ``max_seq_len``).
Padding is applied inside the collate function so batches are rectangular;
padded positions use target = -1 so they can be masked from the loss.

Sequence inputs per step t
--------------------------
q_ids          : int64   [B, T]        — question ID (0 … Q-1)
responses      : float32 [B, T]        — binary correctness r_t ∈ {0, 1}
concept_dists  : float32 [B, T, N]     — multi-hot KC vector c^m_t
co_indices     : int64   [B, T]        — concept-combination index (0 … N'-1)
time_intervals : float32 [B, T]        — log1p seconds since prior interaction
                                         (zeros when unavailable; current XKT
                                         uses its KC-occurrence window)
attrs          : float32 [B, T, ATTR_DIM] — pre-processed attribute features e_t

Attribute feature layout (ATTR_DIM = 2 + dataset question-type count)
---------------------------------------------------------------------
  col 0   : avg response time per question (ms), log1p then z-score, clipped to [-1, 1]
             Computed from train-split students only (parallel to avg_correct)
             so it is a static question attribute consistent with the paper's e_t.
  col 1   : avg_correct (question difficulty), already in [0, 1]
             Recomputed from train-split students only inside get_dataloaders()
             to prevent val/test student responses from leaking into the
             difficulty estimate used as a model feature.
  cols 2…: question_type one-hot using the distinct values in the processed
            dataset. ASSISTments 2009 currently has five values; other
            datasets keep their own vocabularies without remapping.

Target
------
targets : float32 [B, T] — r_t for real steps, -1.0 for padding
"""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from dataset_support import (
    dataset_from_metadata,
    normalise_dataset,
    validate_processed_dataset,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Attribute helpers
# ---------------------------------------------------------------------------

MISSING_QUESTION_TYPE = "__missing_question_type__"


def _question_type_vocab(questions_df: pd.DataFrame) -> tuple[str, ...]:
    """Return a deterministic, dataset-specific question-type vocabulary."""
    values = questions_df["question_type"].fillna(MISSING_QUESTION_TYPE).astype(str)
    return tuple(sorted(values.unique().tolist()))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def split_student_ids(
    logs_df: pd.DataFrame,
    min_seq_len: int = 10,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[set[int], set[int], set[int]]:
    """
    Split student IDs into train / val / test sets using the same logic as
    get_dataloaders(), so that an external step (e.g. PEBG pre-training via
    run_pebg.py) can obtain the exact same train student IDs.

    Parameters must match those passed to get_dataloaders() for the splits
    to be consistent.

    Returns
    -------
    train_sids, val_sids, test_sids : sets of integer student IDs
    """
    counts = logs_df.groupby("student_id").size()
    valid  = sorted(counts[counts >= min_seq_len].index.tolist())

    rng     = np.random.default_rng(seed)
    perm    = rng.permutation(len(valid))
    n_train = int(len(perm) * train_ratio)
    n_val   = int(len(perm) * val_ratio)

    train_sids = {valid[i] for i in perm[:n_train]}
    val_sids   = {valid[i] for i in perm[n_train : n_train + n_val]}
    test_sids  = {valid[i] for i in perm[n_train + n_val :]}

    return train_sids, val_sids, test_sids


def _build_question_tables(
    questions_df: pd.DataFrame,
    question_types: tuple[str, ...],
) -> tuple[dict, dict, dict, dict]:
    """
    Build O(1) lookup tables from questions.csv.

    Returns
    -------
    q_co   : question_id -> co_idx (int)
    q_kcs  : question_id -> sorted list of kc_ids (list[int])
    q_type : question_id -> index into this dataset's question_types (int)
    q_diff : question_id -> avg_correct ∈ [0, 1] (float)
    """
    type_to_idx = {t: i for i, t in enumerate(question_types)}

    q_co: dict[int, int]        = {}
    q_kcs: dict[int, list[int]] = {}
    q_type: dict[int, int]      = {}
    q_diff: dict[int, float]    = {}

    for _, row in questions_df.iterrows():
        qid = int(row["question_id"])

        q_co[qid] = int(row["co_idx"])

        raw = str(row["kc_ids"]) if pd.notna(row["kc_ids"]) else ""
        q_kcs[qid] = [int(k) for k in raw.split("|")] if raw else []

        qt = (
            str(row["question_type"])
            if pd.notna(row["question_type"])
            else MISSING_QUESTION_TYPE
        )
        q_type[qid] = type_to_idx[qt]

        diff = row["avg_correct"]
        q_diff[qid] = float(diff) if pd.notna(diff) else 0.5

    return q_co, q_kcs, q_type, q_diff


def _build_sequences(
    logs_df:     pd.DataFrame,
    q_co:        dict,
    q_kcs:       dict,
    q_type:      dict,
    q_diff:      dict,
    q_rt:        dict,
    num_kcs:     int,
    attr_dim:    int,
    max_seq_len: int,
    min_seq_len: int,
) -> list[dict]:
    """
    Group interactions by student, sort by order_id, tail-truncate to
    max_seq_len, and pack into numpy arrays.

    The avg response time in attrs[:,0] is the per-question mean from training
    interactions (passed in via q_rt); _normalize_response_times() converts it
    to a normalised scalar afterwards.
    """
    sequences: list[dict] = []

    # Sort once globally then let groupby preserve the order within groups.
    logs_sorted = logs_df.sort_values(["student_id", "order_id"])

    for _sid, group in logs_sorted.groupby("student_id", sort=False):
        if len(group) < min_seq_len:
            continue

        group = group.iloc[-max_seq_len:]   # tail-truncate
        T = len(group)

        q_ids_a      = np.empty(T, dtype=np.int64)
        responses_a  = np.empty(T, dtype=np.float32)
        co_a         = np.empty(T, dtype=np.int64)
        concepts_a   = np.zeros((T, num_kcs), dtype=np.float32)
        attrs_a      = np.zeros((T, attr_dim), dtype=np.float32)
        rt_seq_a     = np.zeros(T, dtype=np.float32)   # per-interaction RT (raw ms; normalised later)
        time_a       = np.zeros(T, dtype=np.float32)

        for i, (_, row) in enumerate(group.iterrows()):
            qid = int(row["question_id"])

            q_ids_a[i]    = qid
            responses_a[i] = float(row["correct"])
            co_a[i]       = q_co.get(qid, 0)

            for kc in q_kcs.get(qid, []):
                if 0 <= kc < num_kcs:
                    concepts_a[i, kc] = 1.0

            # attrs column layout (per-question avg rt; normalised later)
            attrs_a[i, 0] = q_rt.get(qid, 0.0)
            attrs_a[i, 1] = q_diff.get(qid, 0.5)
            attrs_a[i, 2 + q_type.get(qid, 0)] = 1.0

            # per-interaction response time (raw ms; missing or invalid → 0.0)
            rt_ms = row.get("response_time_ms", None) if hasattr(row, "get") else row["response_time_ms"]
            rt_seq_a[i] = float(rt_ms) if (pd.notna(rt_ms) and float(rt_ms) > 0) else 0.0

            lag_ms = row.get("time_since_prev_interaction_ms", 0.0)
            if pd.notna(lag_ms) and float(lag_ms) > 0.0:
                time_a[i] = np.log1p(float(lag_ms) / 1000.0)

        sequences.append({
            "student_id":     int(_sid),
            "q_ids":         q_ids_a,
            "responses":     responses_a,
            "co_indices":    co_a,
            "concept_dists": concepts_a,
            "attrs":         attrs_a,
            "rt_seq":        rt_seq_a,
            "time_intervals": time_a,
        })

    return sequences


def _normalize_response_times(
    train_seqs:      list[dict],
    other_seq_lists: list[list[dict]],
) -> tuple[float, float, float, float]:
    """
    Normalises two RT channels using training-set statistics only.

    Channel 1 — attrs[:,0] (per-question avg RT from train students):
        log1p → z-score → clip ±3σ → /3  → [-1,1].

    Channel 2 — rt_seq (per-interaction RT):
        Same pipeline, but separate μ/σ computed from non-missing training
        values only.  Missing values (stored as 0.0) stay 0.0 (sentinel).

    Returns
    -------
    mu_attr, sigma_attr   : log-rt stats for attrs[:,0]
    mu_pirt, sigma_pirt   : log-rt stats for per-interaction RT
    """
    # ---- Channel 1: attrs[:,0] question-level avg RT ----
    valid_attr_parts = [
        np.log1p(s["attrs"][s["attrs"][:, 0] > 0.0, 0])
        for s in train_seqs
        if (s["attrs"][:, 0] > 0.0).any()
    ]
    if valid_attr_parts:
        all_log_rt = np.concatenate(valid_attr_parts)
        mu    = float(all_log_rt.mean())
        sigma = float(all_log_rt.std() + 1e-8)
    else:
        mu, sigma = 0.0, 1.0

    for seqs in [train_seqs] + other_seq_lists:
        for s in seqs:
            rt = s["attrs"][:, 0]
            norm = np.zeros_like(rt)
            valid = rt > 0.0
            if valid.any():
                log_rt = np.log1p(rt[valid])
                norm[valid] = np.clip((log_rt - mu) / sigma, -3.0, 3.0) / 3.0
            s["attrs"][:, 0] = norm

    # ---- Channel 2: rt_seq per-interaction RT ----
    # Collect log1p values for valid (> 0) training-set interactions only.
    valid_log_rt_parts = [
        np.log1p(s["rt_seq"][s["rt_seq"] > 0.0])
        for s in train_seqs
        if (s["rt_seq"] > 0.0).any()
    ]
    if valid_log_rt_parts:
        valid_log_rt = np.concatenate(valid_log_rt_parts)
        mu_pirt    = float(valid_log_rt.mean())
        sigma_pirt = float(valid_log_rt.std() + 1e-8)
    else:
        mu_pirt, sigma_pirt = 0.0, 1.0   # degenerate fallback

    for seqs in [train_seqs] + other_seq_lists:
        for s in seqs:
            rt   = s["rt_seq"]
            norm = np.zeros_like(rt)     # missing positions stay 0.0
            valid = rt > 0.0
            if valid.any():
                log_v = np.log1p(rt[valid])
                norm[valid] = np.clip((log_v - mu_pirt) / sigma_pirt, -3.0, 3.0) / 3.0
            s["rt_seq"] = norm

    return mu, sigma, mu_pirt, sigma_pirt


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class KTDataset(Dataset):
    """Thin wrapper that holds a list of per-student sequence dicts."""

    def __init__(self, sequences: list[dict]) -> None:
        self.sequences = sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict:
        return self.sequences[idx]


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------

def _collate(batch: list[dict], num_kcs: int, attr_dim: int) -> dict:
    """
    Pad variable-length sequences within a batch to the longest sequence.

    Padding
    -------
    q_ids / co_indices : filled with 0
    responses / attrs  : filled with 0.0
    concept_dists      : filled with 0.0
    targets            : filled with -1.0  (sentinel; masked in loss)
    """
    max_T = max(len(s["q_ids"]) for s in batch)
    B     = len(batch)

    q_ids         = torch.zeros(B, max_T, dtype=torch.long)
    responses     = torch.zeros(B, max_T, dtype=torch.float)
    co_indices    = torch.zeros(B, max_T, dtype=torch.long)
    concept_dists = torch.zeros(B, max_T, num_kcs, dtype=torch.float)
    attrs         = torch.zeros(B, max_T, attr_dim, dtype=torch.float)
    rt_seq        = torch.zeros(B, max_T, dtype=torch.float)   # 0.0 = missing sentinel
    time_intervals = torch.zeros(B, max_T, dtype=torch.float)
    targets       = torch.full((B, max_T), -1.0, dtype=torch.float)
    student_ids   = torch.empty(B, dtype=torch.long)

    for i, s in enumerate(batch):
        T = len(s["q_ids"])
        student_ids[i] = int(s["student_id"])
        q_ids[i,         :T] = torch.from_numpy(s["q_ids"])
        responses[i,     :T] = torch.from_numpy(s["responses"])
        co_indices[i,    :T] = torch.from_numpy(s["co_indices"])
        concept_dists[i, :T] = torch.from_numpy(s["concept_dists"])
        attrs[i,         :T] = torch.from_numpy(s["attrs"])
        rt_seq[i,        :T] = torch.from_numpy(s["rt_seq"])
        time_intervals[i, :T] = torch.from_numpy(s["time_intervals"])
        targets[i,       :T] = torch.from_numpy(s["responses"])

    return {
        "q_ids":          q_ids,
        "responses":      responses,
        "co_indices":     co_indices,
        "concept_dists":  concept_dists,
        "time_intervals": time_intervals,
        "attrs":          attrs,
        "rt_seq":         rt_seq,
        "targets":        targets,
        "student_ids":     student_ids,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_dataloaders(
    processed_dir: str | Path,
    pebg_path:     Optional[str | Path] = None,
    max_seq_len:   int   = 200,
    min_seq_len:   int   = 10,
    batch_size:    int   = 32,
    train_ratio:   float = 0.8,
    val_ratio:     float = 0.1,
    seed:          int   = 42,
    num_workers:   int   = 0,
    train_student_ids: Optional[Iterable[int]] = None,
    val_student_ids:   Optional[Iterable[int]] = None,
    test_student_ids:  Optional[Iterable[int]] = None,
    dataset:       Optional[str] = None,
) -> tuple:
    """
    Build train / val / test DataLoaders from the processed ASSISTments tables.

    Parameters
    ----------
    processed_dir : Directory containing the four CSVs from DatasetProcessor.
    pebg_path     : Optional path to pebg_embeddings.pt; loaded into metadata.
    max_seq_len   : Tail-truncate sequences longer than this.
    min_seq_len   : Skip students with fewer interactions than this.
    batch_size    : Batch size for all loaders.
    train_ratio   : Fraction of students in the training split.
    val_ratio     : Fraction of students in the validation split.
                    Remainder goes to test.
    seed          : RNG seed for reproducible splits.
    num_workers   : DataLoader worker processes (0 = single-process).

    Returns
    -------
    (train_loader, val_loader, test_loader, metadata)

    metadata keys
    ~~~~~~~~~~~~~
    num_questions  int               — Q (question vocab size)
    num_kcs        int               — N (number of KC nodes)
    num_combos     int               — N' (number of unique KC combinations)
    attr_dim       int               — 2 + this dataset's question-type count
    question_types list[str]         — ordered categorical vocabulary
    pebg_emb       Tensor | None     — pre-trained embeddings [Q, dim_e]
    n_train        int               — number of sequences in training split
    n_val          int               — number of sequences in validation split
    n_test         int               — number of sequences in test split
    """
    processed_dir = Path(processed_dir)
    dataset = normalise_dataset(dataset) if dataset is not None else None
    validate_processed_dataset(processed_dir, dataset)

    logger.info("Loading preprocessed tables from %s …", processed_dir)
    logs_df      = pd.read_csv(processed_dir / "student_logs.csv")
    questions_df = pd.read_csv(processed_dir / "questions.csv")
    kcs_df       = pd.read_csv(processed_dir / "kcs.csv")
    kc_combos_df = pd.read_csv(processed_dir / "kc_combos.csv")

    num_questions = int(questions_df["question_id"].max()) + 1
    num_kcs       = len(kcs_df)
    num_combos    = int(kc_combos_df["co_idx"].max()) + 1

    logger.info(
        "  Q=%d | N=%d KCs | N'=%d combos | %d interactions across %d students",
        num_questions, num_kcs, num_combos,
        len(logs_df), logs_df["student_id"].nunique(),
    )

    question_types = _question_type_vocab(questions_df)
    attr_dim = 2 + len(question_types)
    logger.info(
        "  Question-type vocabulary: %d values (%s)",
        len(question_types),
        ", ".join(question_types),
    )
    q_co, q_kcs, q_type, q_diff = _build_question_tables(
        questions_df, question_types
    )

    explicit_split = any(
        ids is not None
        for ids in (train_student_ids, val_student_ids, test_student_ids)
    )
    if explicit_split:
        if train_student_ids is None or val_student_ids is None or test_student_ids is None:
            raise ValueError(
                "train_student_ids, val_student_ids, and test_student_ids must "
                "all be supplied when using an explicit student split."
            )
        train_sids_for_diff = {int(sid) for sid in train_student_ids}
        val_sids = {int(sid) for sid in val_student_ids}
        test_sids = {int(sid) for sid in test_student_ids}
    else:
        train_sids_for_diff, val_sids, test_sids = split_student_ids(
            logs_df,
            min_seq_len=min_seq_len,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )

    # ── Recompute q_diff from train students only ────────────────────────────
    # questions.csv contains avg_correct computed from ALL students, including
    # val and test.  Using it directly as attrs[:,1] leaks the aggregate
    # difficulty (as experienced by test students) into the model's inputs.
    # We override q_diff with per-question correctness rates computed from
    # train-split students only; questions not seen in training default to 0.5.
    # split_student_ids() mirrors the permutation used by the split below, so
    # the two sets are guaranteed to be identical for the same seed.
    train_q_correct = (
        logs_df[logs_df["student_id"].isin(train_sids_for_diff)]
        .groupby("question_id")["correct"]
        .mean()
        .to_dict()
    )
    q_diff = {qid: train_q_correct.get(qid, 0.5) for qid in q_diff}
    n_diff_covered = sum(1 for qid in q_diff if qid in train_q_correct)
    logger.info(
        "  q_diff recomputed from train students only "
        "(%d/%d questions with train observations; remainder → 0.5)",
        n_diff_covered, len(q_diff),
    )

    # ── Compute per-question average response time from train students only ──
    # Mirrors the treatment of q_diff: aggregate over train students to produce
    # a static question attribute e_t as defined in the XKT paper (Sec. IV-B).
    train_logs_for_rt = logs_df[
        logs_df["student_id"].isin(train_sids_for_diff)
        & (logs_df["response_time_ms"] > 0)
    ]
    train_q_rt = (
        train_logs_for_rt
        .groupby("question_id")["response_time_ms"]
        .mean()
        .to_dict()
    )
    q_rt = {qid: train_q_rt.get(qid, 0.0) for qid in q_diff}
    n_rt_covered = sum(1 for qid in q_rt if qid in train_q_rt)
    logger.info(
        "  q_rt computed from train students only "
        "(%d/%d questions with train observations; remainder → 0.0 ms)",
        n_rt_covered, len(q_rt),
    )

    logger.info(
        "Building sequences (max_len=%d, min_len=%d) …", max_seq_len, min_seq_len
    )
    all_seqs = _build_sequences(
        logs_df, q_co, q_kcs, q_type, q_diff, q_rt,
        num_kcs, attr_dim, max_seq_len, min_seq_len,
    )
    logger.info("  %d student sequences retained", len(all_seqs))

    if explicit_split:
        train_seqs = [s for s in all_seqs if s["student_id"] in train_sids_for_diff]
        val_seqs   = [s for s in all_seqs if s["student_id"] in val_sids]
        test_seqs  = [s for s in all_seqs if s["student_id"] in test_sids]
    else:
        seq_by_sid = {s["student_id"]: s for s in all_seqs}
        train_seqs = [seq_by_sid[sid] for sid in train_sids_for_diff if sid in seq_by_sid]
        val_seqs   = [seq_by_sid[sid] for sid in val_sids if sid in seq_by_sid]
        test_seqs  = [seq_by_sid[sid] for sid in test_sids if sid in seq_by_sid]

    logger.info(
        "  Split: %d train / %d val / %d test students",
        len(train_seqs), len(val_seqs), len(test_seqs),
    )

    # Normalise response times using training-set statistics only
    mu, sigma, mu_pirt, sigma_pirt = _normalize_response_times(train_seqs, [val_seqs, test_seqs])
    logger.info("  Attr RT normalisation:  log-rt μ=%.3f σ=%.3f", mu, sigma)
    logger.info("  Per-interaction RT normalisation: log-rt μ=%.3f σ=%.3f", mu_pirt, sigma_pirt)

    collate = partial(_collate, num_kcs=num_kcs, attr_dim=attr_dim)

    def _make_loader(seqs, shuffle):
        return DataLoader(
            KTDataset(seqs),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            num_workers=num_workers,
        )

    train_loader = _make_loader(train_seqs, shuffle=True)
    val_loader   = _make_loader(val_seqs,   shuffle=False)
    test_loader  = _make_loader(test_seqs,  shuffle=False)

    # Load PEBG pre-trained question embeddings (optional)
    pebg_emb: Optional[torch.Tensor] = None
    if pebg_path is not None:
        p = Path(pebg_path)
        if p.exists():
            payload  = torch.load(p, map_location="cpu", weights_only=True)
            pebg_dataset = dataset_from_metadata(payload)
            if dataset is not None and pebg_dataset != dataset:
                raise ValueError(
                    f"PEBG artifact {p} is for {pebg_dataset}, not {dataset}."
                )
            pebg_emb = payload["question_embeddings"]   # [Q, dim_e]
            if pebg_emb.shape[0] != num_questions:
                raise ValueError(
                    f"PEBG artifact {p} has {pebg_emb.shape[0]} questions; "
                    f"processed data has {num_questions}."
                )
            logger.info(
                "  Loaded PEBG embeddings: %d × %d",
                pebg_emb.shape[0], pebg_emb.shape[1],
            )
        else:
            logger.warning("pebg_path %s not found; embeddings will be random", p)

    return train_loader, val_loader, test_loader, {
        "dataset":       dataset,
        "num_questions": num_questions,
        "num_kcs":       num_kcs,
        "num_combos":    num_combos,
        "attr_dim":      attr_dim,
        "question_types": list(question_types),
        "time_interval_encoding": "log1p_seconds_since_previous_interaction",
        "pebg_emb":      pebg_emb,
        "n_train":       len(train_seqs),
        "n_val":         len(val_seqs),
        "n_test":        len(test_seqs),
        "train_student_ids": sorted(int(s["student_id"]) for s in train_seqs),
        "val_student_ids":   sorted(int(s["student_id"]) for s in val_seqs),
        "test_student_ids":  sorted(int(s["student_id"]) for s in test_seqs),
    }
