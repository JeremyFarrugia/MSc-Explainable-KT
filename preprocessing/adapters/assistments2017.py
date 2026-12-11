"""
Adapter for the ASSISTments 2017 data export in ``assist2017.csv``.

The export contains one action per row and many precomputed/student-level
features. XKT preprocessing intentionally keeps only the small causal core:
student, question, KC, response, first-attempt/original flags, response time,
question type, help indicators, and timestamps. The shared processor applies
the actual filtering.

Dataset-specific decisions
--------------------------
* ``problemId`` is reused across academic years, so the question key is
  ``"<academic-year>::<problemId>"``.
* ``skill`` is the KC identity. The sentinel ``noskill`` is converted to a
  blank KC so the shared processor reports and removes it as unannotated.
* A first-action hint/help request has ``correct=0`` in this export despite no
  submitted answer. It is marked ``is_marked=False`` and removed by the shared
  processor instead of being treated as an incorrect graded response.
* ``timeTaken`` is seconds and is converted to integer milliseconds.
* Absolute timestamps are retained in milliseconds. ``end_time_ms`` is
  reconstructed as ``start + timeTaken`` because this agrees with the raw end
  time for >99% of rows and avoids known raw end-time artefacts.
* ``hintTotal`` is documented as hints requested, not hints available. It is
  therefore not mapped to the processor's structural question ``hint_total``;
  that field is set to zero.
* ``problemType`` is preserved verbatim. Its categorical vocabulary belongs
  to this dataset and is derived dynamically by the model data loader.

All whole-student aggregates, BKT states, affect-model outputs, demographics,
and undocumented engineered features are deliberately ignored.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

from preprocessing.schema import RawInteraction


_REQUIRED_COLUMNS = {
    "studentId",
    "SY ASSISTments Usage",
    "action_num",
    "skill",
    "problemId",
    "problemType",
    "startTime",
    "timeTaken",
    "correct",
    "original",
    "hint",
    "hintCount",
    "bottomHint",
    "attemptCount",
}

_MISSING_SKILLS = {"", "noskill", "na", "null", "nan", "none"}


def iter_interactions(path: str | Path) -> Iterator[RawInteraction]:
    """Parse ASSISTments 2017 rows into the shared interaction schema."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = set(reader.fieldnames or [])
        missing = sorted(_REQUIRED_COLUMNS - fieldnames)
        if missing:
            raise ValueError(
                "ASSISTments 2017 input is missing required columns: "
                + ", ".join(missing)
            )

        for row_number, row in enumerate(reader, start=2):
            try:
                student_id = row["studentId"].strip()
                academic_year = row["SY ASSISTments Usage"].strip()
                raw_problem_id = row["problemId"].strip()
                order_id = _to_int(row["action_num"])
                original = _to_int(row["original"])
                attempt_count = _to_int(row["attemptCount"])
                hint = _to_int(row["hint"], default=0)
                correct_raw = _to_int(row["correct"], default=-1)

                duration_s = _to_float(row["timeTaken"], default=0.0)
                if duration_s < 0:
                    duration_s = 0.0
                response_time_ms = int(round(duration_s * 1000.0))

                start_time_s = _to_float(row["startTime"], default=-1.0)
                start_time_ms = (
                    int(round(start_time_s * 1000.0))
                    if start_time_s >= 0
                    else None
                )
                end_time_ms = (
                    start_time_ms + response_time_ms
                    if start_time_ms is not None
                    else None
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid ASSISTments 2017 value at CSV row {row_number}: {exc}"
                ) from exc

            raw_skill = row["skill"].strip()
            skill = "" if raw_skill.lower() in _MISSING_SKILLS else raw_skill

            # A hint/help action is ungraded in this export: correct is stored
            # as zero, but the student did not submit an answer.
            is_marked = correct_raw in (0, 1) and hint == 0
            correct = correct_raw if correct_raw in (0, 1) else 0

            yield RawInteraction(
                order_id=order_id,
                student_id=student_id,
                question_id=f"{academic_year}::{raw_problem_id}",
                skill_id=skill,
                skill_name=skill,
                correct=correct,
                attempt_count=attempt_count,
                original=original,
                ms_first_response=response_time_ms,
                hint_count=_to_int(row["hintCount"], default=0),
                # Unlike ASSIST09, this export does not provide a reliable
                # structural "hints available" field.
                hint_total=0,
                bottom_hint=_to_int(row["bottomHint"], default=0),
                question_type=(row["problemType"].strip() or None),
                text_content=None,
                start_time_ms=start_time_ms,
                end_time_ms=end_time_ms,
                is_marked=is_marked,
            )
def _to_int(value: str, default: int | None = None) -> int:
    """Parse integer-like CSV values, accepting strings such as ``1.0``."""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        if default is None:
            raise
        return default


def _to_float(value: str, default: float | None = None) -> float:
    """Parse a floating-point CSV value."""
    try:
        return float(value)
    except (TypeError, ValueError):
        if default is None:
            raise
        return default
