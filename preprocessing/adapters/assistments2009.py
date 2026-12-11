"""
Adapter for the ASSISTments 2009 Skill-Builder dataset.

Reference:
    Feng, M., Heffernan, N., & Koedinger, K. (2009). Addressing the assessment
    challenge with an online system that tutors as it assesses.
    User Modeling and User-Adapted Interaction, 19(3), 243-266.

Expected input: assist2009-skill-builder.csv
Columns (after stripping the leading unnamed index):
    order_id, assignment_id, user_id, assistment_id, problem_id, original,
    correct, attempt_count, ms_first_response, tutor_mode, answer_type,
    sequence_id, student_class_id, position, type, base_sequence_id,
    skill_id, skill_name, teacher_id, school_id, hint_count, hint_total,
    overlap_time, template_id, answer_id, answer_text, first_action,
    bottom_hint, opportunity, opportunity_original

The adapter performs NO filtering — it yields one RawInteraction per raw row.
All filtering decisions (first-attempt only, original problems only, etc.)
are the responsibility of the processor so they can be changed without
touching this file.
"""

import csv
from pathlib import Path
from typing import Iterator

from preprocessing.schema import RawInteraction

# Name of the leading unnamed index column present in the skill-builder CSV.
# Set to None if the file has no such column.
_INDEX_COL = ""


def iter_interactions(path: str | Path) -> Iterator[RawInteraction]:
    """
    Parse the ASSIST09 skill-builder CSV and yield one RawInteraction per
    atomic skill per row.

    The collapsed skill-builder file stores multi-skill questions as a single
    row with skill_id = "id1_id2_..._idk" (underscore-separated atomic IDs).
    This function expands each such row into k RawInteraction objects — one per
    atomic skill — so the processor can build the correct KC combo frozensets.

    A first pass over the file builds an atomic_id → skill_name lookup from
    rows where skill_id is a single (non-composite) ID.  This is needed because
    the skill_name field in composite rows only stores one name, which may not
    match all component skills.  The ~18 atomic IDs that only appear inside
    composite rows and have no standalone entry are assigned the placeholder
    name "skill_<id>" so they still receive a unique identity in the KC vocab.

    Args:
        path: Path to assist2009-skill-builder.csv.

    Yields:
        RawInteraction for each (row, atomic_skill) combination.
    """
    path = Path(path)

    # ── First pass: build atomic skill_id → skill_name lookup ────────────────
    # The skill_name in composite rows reflects only one of the component
    # skills, so we recover accurate names exclusively from single-skill rows.
    atomic_skill_names: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            skill_id = row["skill_id"].strip()
            if not skill_id or skill_id.upper() in ("NA", "NULL", "NAN"):
                continue
            if "_" not in skill_id:
                name = row["skill_name"].strip()
                if name and skill_id not in atomic_skill_names:
                    atomic_skill_names[skill_id] = name

    # ── Second pass: expand composite skill_ids and yield interactions ────────
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)

        for row in reader:
            # The skill-builder file has a leading unnamed index column ("").
            # We ignore it; everything else maps directly to RawInteraction.

            skill_id = row["skill_id"].strip()

            # bottom_hint and answer_text can be "NA" strings in this dataset.
            bottom_hint = _to_int(row.get("bottom_hint", "0"), default=0)

            # A small number of rows have negative ms_first_response due to
            # data collection artefacts; clamp to non-negative.
            ms_first_response = abs(int(row["ms_first_response"]))

            # Rows with missing KC annotations are passed through with empty
            # skill_id/skill_name so the processor's _filter can count them in
            # the drop report ("blank / unnamed KC").  Silently skipping them
            # here would make the drop report undercount and break the row-count
            # audit trail.  The processor already handles blank skill_name.
            if not skill_id or skill_id.upper() in ("NA", "NULL", "NAN"):
                yield RawInteraction(
                    order_id          = int(row["order_id"]),
                    student_id        = row["user_id"].strip(),
                    question_id       = row["problem_id"].strip(),
                    skill_id          = "",
                    skill_name        = "",
                    correct           = int(row["correct"]),
                    attempt_count     = int(row["attempt_count"]),
                    original          = int(row["original"]),
                    ms_first_response = ms_first_response,
                    hint_count        = int(row["hint_count"]),
                    hint_total        = int(row["hint_total"]),
                    bottom_hint       = bottom_hint,
                    question_type     = row.get("answer_type", "").strip() or None,
                    text_content      = None,
                )
                continue

            # Split composite skill_ids (e.g. "1_13" → ["1", "13"]) and yield
            # one RawInteraction per atomic skill so the processor can build the
            # correct KC frozenset for each question.  The first atomic KC is
            # the "primary" row (is_kc_expansion=False); subsequent ones are
            # tagged as expansion rows so the processor can exclude them from
            # drop-count statistics without losing the KC information.
            for i, atomic_id in enumerate(skill_id.split("_")):
                # Resolve the skill name from the first-pass lookup.  Fall back
                # to a unique placeholder for the ~18 IDs that only appear
                # inside composite rows and have no standalone name entry.
                name = atomic_skill_names.get(atomic_id) or f"skill_{atomic_id}"

                yield RawInteraction(
                    order_id          = int(row["order_id"]),
                    student_id        = row["user_id"].strip(),
                    question_id       = row["problem_id"].strip(),
                    skill_id          = atomic_id,
                    skill_name        = name,
                    correct           = int(row["correct"]),
                    attempt_count     = int(row["attempt_count"]),
                    original          = int(row["original"]),
                    ms_first_response = ms_first_response,
                    hint_count        = int(row["hint_count"]),
                    hint_total        = int(row["hint_total"]),
                    bottom_hint       = bottom_hint,
                    question_type     = row.get("answer_type", "").strip() or None,
                    text_content      = None,  # Not available in ASSIST09
                    is_kc_expansion   = (i > 0),
                )


def _to_int(value: str, default: int = 0) -> int:
    """Convert a string to int, returning `default` for non-numeric values."""
    try:
        return int(value)
    except (ValueError, TypeError):
        return default
