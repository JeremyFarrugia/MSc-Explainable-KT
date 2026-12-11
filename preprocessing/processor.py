"""
Dataset-agnostic processor for the XKT preprocessing pipeline.

Consumes a stream of RawInteraction objects (from any adapter) and produces
four normalised CSV tables:

    kcs.csv          — knowledge concept vocabulary (N concepts)
    kc_combos.csv    — unique concept-set combinations (N' combos, the N' mapping)
    questions.csv    — one row per question with aggregated KC info and stats
    student_logs.csv — one row per (student, question) interaction, time-ordered

Design decisions
----------------
* Filtering (first attempt, original problems, marked responses only) is
  applied here, not in the adapter, so it can be changed without touching
  dataset-specific code.
* A question can be annotated with multiple KCs (multiple raw rows).  KCs are
  aggregated per question into a pipe-separated list, sorted by skill_id for
  determinism.
* The KC combo index (co_idx) maps each unique *frozenset* of skill_ids for a
  question to a sequential integer — this is the N' vocab used by
  MultiFeatureEmbedding (Eq. 1, 4 in the XKT paper).
* Question-level stats (avg_correct, avg_response_time_ms) are computed from
  filtered rows only (original=1, attempt_count=1), so they reflect genuine
  first-attempt performance.
  WARNING — data leakage risk: these stats are computed from ALL retained
  students (no train/val/test split is applied at this stage).  Do NOT use
  avg_correct or avg_response_time_ms directly as model input features;
  doing so leaks val/test student responses into the model.  They are retained
  in questions.csv for offline statistical analysis and as PEBG inputs (where
  the leakage is corrected in run_pebg.py via --student-logs).  The XKT data
  pipeline (xkt/data.py) overrides avg_correct with train-only values at
  runtime before building sequence tensors.
* Student logs are sorted by order_id within each student to preserve the
  temporal interaction sequence. order_id is kept in the output for
  post-hoc integrity verification.
* KC merging (merge_duplicate_kcs=True, default): The ASSIST09 dataset
  assigns distinct skill_ids to what are effectively the same knowledge
  concept (e.g. eight separate skill_ids all named "Table").  When enabled,
  KCs are deduplicated by skill_name so the model sees one unified mastery
  trajectory per concept rather than artificially fragmented ones.  This
  matches standard practice in the KT literature and is consistent with the
  KC counts reported in the XKT paper (Section V-A).
* Re-indexing: question_id and student_id are remapped to dense sequential
  integers (0..Q-1 and 0..S-1) after all filtering, so they can be used
  directly as nn.Embedding indices without a separate lookup table.
"""

import csv
import logging
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator

from preprocessing.schema import RawInteraction

logger = logging.getLogger(__name__)


class DatasetProcessor:
    """
    Builds and writes the four output tables from a stream of RawInteractions.

    Usage
    -----
        processor = DatasetProcessor(output_dir="processed/")
        processor.run(adapter.iter_interactions("data.csv"))
    """

    def __init__(
        self,
        output_dir: str | Path,
        min_seq_len: int = 5,
        merge_duplicate_kcs: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.min_seq_len = min_seq_len
        # When True, skill_ids that share the same skill_name are collapsed
        # into a single KC with one kc_id.  See module docstring for rationale.
        self.merge_duplicate_kcs = merge_duplicate_kcs
        # Populated during run() and printed in the drop report.
        self._drops: dict[str, int] = {}

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(self, interactions: Iterable[RawInteraction]) -> None:
        """
        Process all interactions and write the four CSV output tables.

        Args:
            interactions: Any iterable of RawInteraction (from an adapter).
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._drops = {}  # reset in case run() is called more than once

        logger.info("Reading and filtering interactions…")
        filtered = list(self._filter(interactions))
        logger.info(f"  {len(filtered):,} rows after filtering")

        logger.info(
            "Building KC vocabulary%s…",
            " (merging duplicates by name)" if self.merge_duplicate_kcs else "",
        )
        kc_vocab = self._build_kc_vocab(filtered, self.merge_duplicate_kcs)

        logger.info("Building KC combo index (N' mapping)…")
        question_kcs, combo_index = self._build_combo_index(filtered, kc_vocab)

        logger.info("Building questions table…")
        questions = self._build_questions(filtered, question_kcs, combo_index)

        logger.info("Building student logs…")
        student_logs = list(self._build_student_logs(filtered, questions))

        logger.info(f"Filtering students with fewer than {self.min_seq_len} interactions…")
        student_logs = self._filter_short_sequences(student_logs)

        logger.info("Re-indexing question_id and student_id to dense sequential integers…")
        questions, student_logs = self._reindex(questions, student_logs)

        logger.info("Writing output tables…")
        self._write_kcs(kc_vocab)
        self._write_kc_combos(combo_index)
        self._write_questions(questions)
        self._write_student_logs(student_logs)

        self._log_summary(kc_vocab, combo_index, questions, student_logs)

    # ── Filtering ──────────────────────────────────────────────────────────────

    def _filter(self, interactions: Iterable[RawInteraction]) -> Iterator[RawInteraction]:
        """
        Retain only first-attempt rows on original (non-scaffold) problems.

        Conditions:
            original == 1  — exclude scaffold sub-problems
            attempt_count == 1  — exclude re-attempts (keeps cold knowledge)
            skill_name non-blank  — exclude rows with unnamed KCs
            is_marked  — exclude hint/help actions with no graded answer
        """
        n_scaffold = n_reattempt = n_blank_kc = n_unmarked = 0
        for row in interactions:
            if row.original != 1:
                # Only count primary rows; expansion rows from the same raw
                # interaction are dropped silently (they aren't separate raw rows).
                if not row.is_kc_expansion:
                    n_scaffold += 1
            elif row.attempt_count != 1:
                if not row.is_kc_expansion:
                    n_reattempt += 1
            elif not row.skill_name.strip():
                if not row.is_kc_expansion:
                    n_blank_kc += 1
            elif not row.is_marked:
                if not row.is_kc_expansion:
                    n_unmarked += 1
            else:
                yield row
        self._drops["scaffold / non-original problems"] = n_scaffold
        self._drops["re-attempts (attempt_count > 1)"] = n_reattempt
        self._drops["blank / unnamed KC"] = n_blank_kc
        self._drops["unmarked hint/help actions"] = n_unmarked

    # ── KC vocabulary ──────────────────────────────────────────────────────────

    def _build_kc_vocab(
        self, interactions: list[RawInteraction], merge_duplicate_kcs: bool
    ) -> dict[str, dict]:
        """
        Build a mapping  skill_id → {kc_id (int), kc_name}.

        merge_duplicate_kcs=True (default)
        ---------------------------------
        skill_ids that share an identical skill_name are treated as the same
        knowledge concept and assigned the same kc_id.  kc_ids are assigned
        sequentially by sorted skill_name, so the mapping is deterministic.
        Multiple raw skill_ids collapse into fewer unique kc_ids; the vocab
        dict still has one entry per raw skill_id so that downstream lookups
        (``kc_vocab[row.skill_id]``) remain unchanged.

        merge_duplicate_kcs=False
        -------------------------
        Each skill_id gets its own kc_id regardless of name.  kc_ids are
        assigned sequentially by sorted skill_id.
        """
        if merge_duplicate_kcs:
            # --- Collect all (skill_name → set of skill_ids) ---
            name_to_ids: dict[str, set] = defaultdict(set)
            for row in interactions:
                name_to_ids[row.skill_name.strip()].add(row.skill_id)

            # Assign kc_id sequentially by sorted name for determinism.
            name_to_kc_id = {
                name: kc_id for kc_id, name in enumerate(sorted(name_to_ids))
            }

            # Build vocab: one entry per raw skill_id pointing at its kc_id.
            vocab: dict[str, dict] = {}
            for name, skill_ids in name_to_ids.items():
                kc_id = name_to_kc_id[name]
                for sid in skill_ids:
                    vocab[sid] = {"kc_id": kc_id, "kc_name": name}

            n_raw = len(vocab)
            n_unique = len(name_to_ids)
            if n_raw != n_unique:
                logger.info(
                    "  Merged %d raw skill_ids → %d unique KCs by name "
                    "(%d duplicates collapsed)",
                    n_raw, n_unique, n_raw - n_unique,
                )
            return vocab

        else:
            # --- One kc_id per skill_id, sorted by skill_id ---
            seen: dict[str, str] = {}
            for row in interactions:
                if row.skill_id not in seen:
                    seen[row.skill_id] = row.skill_name
            vocab = {}
            for kc_id, (skill_id, skill_name) in enumerate(sorted(seen.items())):
                vocab[skill_id] = {"kc_id": kc_id, "kc_name": skill_name}
            return vocab

    # ── KC combo index (N') ────────────────────────────────────────────────────

    def _build_combo_index(
        self,
        interactions: list[RawInteraction],
        kc_vocab: dict[str, dict],
    ) -> tuple[dict[str, frozenset], dict[frozenset, int]]:
        """
        Build the N' mapping: each unique frozenset of kc_ids per question
        gets a sequential co_idx integer.

        Returns
        -------
        question_kcs  : dict[question_id → frozenset of kc_ids (int)]
        combo_index   : dict[frozenset of kc_ids → co_idx (int)]
        """
        # Aggregate all kc_ids seen per question.
        raw_kcs: dict[str, set] = defaultdict(set)
        for row in interactions:
            if row.skill_id in kc_vocab:
                raw_kcs[row.question_id].add(kc_vocab[row.skill_id]["kc_id"])

        question_kcs: dict[str, frozenset] = {
            qid: frozenset(kc_ids) for qid, kc_ids in raw_kcs.items()
        }

        # Assign a co_idx to each unique combination, sorted for determinism.
        unique_combos = sorted(
            {combo for combo in question_kcs.values()},
            key=lambda s: sorted(s),
        )
        combo_index: dict[frozenset, int] = {
            combo: idx for idx, combo in enumerate(unique_combos)
        }
        return question_kcs, combo_index

    # ── Questions table ────────────────────────────────────────────────────────

    def _build_questions(
        self,
        interactions: list[RawInteraction],
        question_kcs: dict[str, frozenset],
        combo_index: dict[frozenset, int],
    ) -> dict[str, dict]:
        """
        Build one record per question with aggregated KC info and usage stats.

        Stats (avg_correct, avg_response_time_ms) are computed across all
        filtered interactions for that question — i.e. first-attempt, original.
        """
        # Accumulate per-question stats.
        stats: dict[str, dict] = defaultdict(lambda: {
            "correct_sum": 0,
            "response_time_sum": 0,
            "count": 0,
            "hint_total": 0,
            "question_type": None,
            "text_content": None,
        })

        for row in interactions:
            s = stats[row.question_id]
            s["correct_sum"] += row.correct
            s["response_time_sum"] += row.ms_first_response
            s["count"] += 1
            s["hint_total"] = row.hint_total  # Structural, same for all rows. I believe it indicates the total number of hints available for that question, not a student-specific value.
            if s["question_type"] is None and row.question_type:
                s["question_type"] = row.question_type
            if s["text_content"] is None and row.text_content:
                s["text_content"] = row.text_content

        questions: dict[str, dict] = {}
        for question_id, s in stats.items():
            kc_set = question_kcs.get(question_id, frozenset())
            kc_ids_sorted = sorted(kc_set)  # deterministic pipe-sep string
            count = s["count"]
            questions[question_id] = {
                "question_id":          question_id,
                "kc_ids":               "|".join(str(k) for k in kc_ids_sorted), # Easier multi-hot encoding
                "co_idx":               combo_index.get(kc_set, -1),            # 1-hot index of the KC combo, or -1 if no KCs (shouldn't happen after filtering)
                "question_type":        s["question_type"],
                "avg_correct":          round(s["correct_sum"] / count, 4),
                "avg_response_time_ms": int(s["response_time_sum"] / count), # Rounded to nearest ms - Consider rounding to 100ms for more realistic response time buckets?
                "hint_total":           s["hint_total"],
                "text_content":         s["text_content"],
            }
        return questions

    # ── Student logs ───────────────────────────────────────────────────────────

    def _build_student_logs(
        self,
        interactions: list[RawInteraction],
        questions: dict[str, dict],
    ) -> Iterator[dict]:
        """
        Yield one record per (student, question) interaction.

        Multiple KC rows for the same (student, question, order_id) are
        deduplicated — only the first encountered row produces a log entry,
        since KC info lives in the questions table.

        Records are yielded ordered by (student_id, order_id) so that the
        output file is already in correct temporal sequence per student.
        """
        # Deduplicate: a single interaction can appear in multiple rows when a
        # question has multiple KCs. Use (student_id, question_id, order_id)
        # as the unique key and aggregate its KC identities for lag tracking.
        logs_by_key: dict[tuple, dict] = {}

        for row in interactions:
            key = (row.student_id, row.question_id, row.order_id)
            if key in logs_by_key:
                # Expected: composite skill_id rows are expanded into multiple
                # RawInteractions by the adapter (one per atomic KC) — they all
                # share the same (student_id, question_id, order_id).  Keep
                # only the first; KC info is stored in the questions table.
                logs_by_key[key]["_skill_ids"].add(row.skill_id)
                continue

            logs_by_key[key] = {
                "student_id":       row.student_id,
                "question_id":      row.question_id,
                "order_id":         row.order_id,
                "correct":          row.correct,
                "hint_count":       row.hint_count,
                "bottom_hint":      row.bottom_hint,
                "is_scaffold":      0,  # Always 0 after filtering (original==1)
                "response_time_ms": row.ms_first_response,
                "start_time_ms":     row.start_time_ms,
                "end_time_ms":       row.end_time_ms,
                "_skill_ids":        {row.skill_id},
            }

        raw_logs = list(logs_by_key.values())

        # Log the number of KC-expansion rows that were folded into the
        # questions table.  These are NOT included in _drops because they were
        # never separate raw CSV rows — they are artefacts of the adapter's
        # composite skill_id expansion and would distort the audit arithmetic.
        n_expansion = len(interactions) - len(raw_logs)
        logger.info("  %s KC-expansion rows folded into questions table", f"{n_expansion:,}")

        # Sort by timestamp when available, with order_id as a deterministic
        # tie-breaker. Timestamp-free datasets retain their existing order_id
        # behaviour.
        raw_logs.sort(
            key=lambda r: (
                r["student_id"],
                (
                    r["start_time_ms"]
                    if r["start_time_ms"] is not None
                    else r["order_id"]
                ),
                r["order_id"],
            )
        )

        # Preserve causal timing information for timestamped datasets.
        #
        # time_since_prev_interaction_ms:
        #   start(current) - end(previous retained interaction for student)
        #
        # time_since_skill_ms:
        #   minimum elapsed time since any KC on the current interaction was
        #   previously seen in that student's retained sequence. For the
        #   single-KC ASSISTments 2017 export this is the exact same-KC lag.
        #
        # First observations use zero plus an explicit has_prior_* flag so
        # downstream code can distinguish "unseen" from an actual zero gap.
        if any(r["start_time_ms"] is not None for r in raw_logs):
            previous_end_by_student: dict[str, int] = {}
            previous_end_by_student_kc: dict[tuple[str, str], int] = {}

            for log in raw_logs:
                student_id = log["student_id"]
                start_ms = log["start_time_ms"]
                end_ms = log["end_time_ms"]

                if start_ms is None:
                    log["time_since_prev_interaction_ms"] = 0
                    log["has_prior_interaction"] = 0
                    log["time_since_skill_ms"] = 0
                    log["has_prior_skill"] = 0
                    continue

                previous_end = previous_end_by_student.get(student_id)
                log["has_prior_interaction"] = int(previous_end is not None)
                log["time_since_prev_interaction_ms"] = (
                    max(0, start_ms - previous_end)
                    if previous_end is not None
                    else 0
                )

                kc_lags = []
                for skill_id in log["_skill_ids"]:
                    previous_kc_end = previous_end_by_student_kc.get(
                        (student_id, skill_id)
                    )
                    if previous_kc_end is not None:
                        kc_lags.append(max(0, start_ms - previous_kc_end))

                log["has_prior_skill"] = int(bool(kc_lags))
                log["time_since_skill_ms"] = min(kc_lags) if kc_lags else 0

                effective_end = end_ms if end_ms is not None else start_ms
                previous_end_by_student[student_id] = effective_end
                for skill_id in log["_skill_ids"]:
                    previous_end_by_student_kc[(student_id, skill_id)] = effective_end

        yield from raw_logs

    # ── Re-indexing ───────────────────────────────────────────────────────────

    def _reindex(
        self,
        questions: dict[str, dict],
        student_logs: list[dict],
    ) -> tuple[dict[str, dict], list[dict]]:
        """
        Remap raw question_id and student_id to dense sequential integers.

        Raw IDs from the dataset are arbitrary (and often large) integers that
        cannot be used directly as nn.Embedding indices.  After all filtering
        is complete we assign:

            question_id  →  0 .. Q-1  (sorted by raw question_id)
            student_id   →  0 .. S-1  (sorted by raw student_id)

        The questions dict keys and student_log rows are updated in-place so
        all downstream writers see the new integer IDs.
        """
        # Build question mapping over all questions that survived filtering.
        sorted_qids = sorted(questions.keys())
        qid_map: dict[str, int] = {raw: new for new, raw in enumerate(sorted_qids)}

        # Build student mapping over students that survived sequence filtering.
        raw_student_ids = sorted({r["student_id"] for r in student_logs})
        sid_map: dict[str, int] = {raw: new for new, raw in enumerate(raw_student_ids)}

        # Apply to questions table.
        for raw_qid, q in questions.items():
            q["question_id"] = qid_map[raw_qid]

        # Apply to student logs.
        for r in student_logs:
            r["student_id"] = sid_map[r["student_id"]]
            r["question_id"] = qid_map[r["question_id"]]

        logger.info(
            "  question_id : 0..%d  (%d questions)",
            len(qid_map) - 1, len(qid_map),
        )
        logger.info(
            "  student_id  : 0..%d  (%d students)",
            len(sid_map) - 1, len(sid_map),
        )
        return questions, student_logs

    # ── Sequence-length filter ───────────────────────────────────────────────

    def _filter_short_sequences(self, logs: list[dict]) -> list[dict]:
        """
        Drop all interactions belonging to students whose total sequence length
        is below self.min_seq_len.  The logs must already be sorted by student.
        """
        from collections import Counter
        seq_lens: Counter = Counter(r["student_id"] for r in logs)
        kept = [r for r in logs if seq_lens[r["student_id"]] >= self.min_seq_len]
        n_dropped_students = sum(1 for n in seq_lens.values() if n < self.min_seq_len)
        n_dropped_interactions = len(logs) - len(kept)
        logger.info(
            f"  Dropped {n_dropped_students:,} students / "
            f"{n_dropped_interactions:,} interactions "
            f"(seq_len < {self.min_seq_len})"
        )
        self._drops[f"students below min_seq_len={self.min_seq_len} (interactions removed)"] = n_dropped_interactions
        self._drops[f"students below min_seq_len={self.min_seq_len} (students removed)"] = n_dropped_students
        return kept

    # ── Writers ────────────────────────────────────────────────────────────────

    def _write_kcs(self, kc_vocab: dict[str, dict]) -> None:
        path = self.output_dir / "kcs.csv"
        # Deduplicate by kc_id: when merge_duplicate_kcs=True multiple
        # skill_ids share the same kc_id — we only want one row per unique KC.
        unique_kcs = {v["kc_id"]: v for v in kc_vocab.values()}
        rows = sorted(unique_kcs.values(), key=lambda r: r["kc_id"])
        self._write_csv(path, ["kc_id", "kc_name"], rows)
        logger.info(f"  → {path}  ({len(rows):,} KCs)")

    def _write_kc_combos(self, combo_index: dict[frozenset, int]) -> None:
        path = self.output_dir / "kc_combos.csv"
        rows = [
            {"co_idx": idx, "kc_ids": "|".join(str(k) for k in sorted(combo))}
            for combo, idx in sorted(combo_index.items(), key=lambda x: x[1])
        ]
        self._write_csv(path, ["co_idx", "kc_ids"], rows)
        logger.info(f"  → {path}  ({len(rows):,} combos, N')")

    def _write_questions(self, questions: dict[str, dict]) -> None:
        path = self.output_dir / "questions.csv"
        cols = [
            "question_id", "kc_ids", "co_idx", "question_type",
            "avg_correct", "avg_response_time_ms", "hint_total", "text_content",
        ]
        rows = sorted(questions.values(), key=lambda r: r["question_id"])
        self._write_csv(path, cols, rows)
        logger.info(f"  → {path}  ({len(rows):,} questions)")

    def _write_student_logs(self, logs: list[dict]) -> None:
        path = self.output_dir / "student_logs.csv"
        cols = [
            "student_id", "question_id", "order_id", "correct",
            "hint_count", "bottom_hint", "is_scaffold", "response_time_ms",
        ]
        if any(r.get("start_time_ms") is not None for r in logs):
            cols.extend([
                "start_time_ms", "end_time_ms",
                "time_since_prev_interaction_ms", "has_prior_interaction",
                "time_since_skill_ms", "has_prior_skill",
            ])
        self._write_csv(path, cols, logs)
        logger.info(f"  → {path}  ({len(logs):,} interactions)")

    @staticmethod
    def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    # ── Summary ────────────────────────────────────────────────────────────────

    def _log_summary(
        self,
        kc_vocab: dict,
        combo_index: dict,
        questions: dict,
        student_logs: list,
    ) -> None:
        # Count unique KCs (kc_vocab maps raw skill_ids, so deduplicate by kc_id).
        n_unique_kcs = len({v["kc_id"] for v in kc_vocab.values()})
        student_ids = {r["student_id"] for r in student_logs}

        # ── Drop report ───────────────────────────────────────────────────────
        # Separate student-count drops from interaction-count drops so the
        # report groups them sensibly.
        interaction_drops = {
            k: v for k, v in self._drops.items()
            if "students removed" not in k
        }
        student_drops = {
            k: v for k, v in self._drops.items()
            if "students removed" in k
        }
        total_dropped_rows = sum(interaction_drops.values())

        logger.info("─" * 55)
        logger.info("Drop report  (raw rows excluded from final dataset)")
        logger.info("─" * 55)
        for reason, count in interaction_drops.items():
            logger.info("  %8s  %s", f"{count:,}", reason)
        if student_drops:
            for reason, count in student_drops.items():
                logger.info("  %8s  %s", f"{count:,}", reason)
        logger.info("─" * 55)
        logger.info("  %8s  total rows dropped", f"{total_dropped_rows:,}")
        logger.info("─" * 55)

        # ── Dataset summary ───────────────────────────────────────────────────
        logger.info("─" * 55)
        logger.info("Final dataset")
        logger.info("─" * 55)
        logger.info(f"  KCs (N)           : {n_unique_kcs:,}")
        logger.info(f"  KC combos (N')    : {len(combo_index):,}")
        logger.info(f"  Questions         : {len(questions):,}")
        logger.info(f"  Students          : {len(student_ids):,}")
        logger.info(f"  Interactions      : {len(student_logs):,}")
        logger.info("─" * 55)
