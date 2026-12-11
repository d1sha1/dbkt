"""Converting datasets into the standard table described in :mod:`dbkt.data`.

Most datasets are a CSV with one row per answer, so :func:`load_csv` with a
column mapping covers them. To support a new dataset, either call
:func:`load_csv` with the right column names, or add a preset to
:data:`PRESETS` so it can be used by name from the command line.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class CsvFormat:
    """How a CSV file's columns map onto the standard table."""

    student: str
    question: str
    skill: str
    correct: str
    order: str | None = None
    """Column giving answer order, such as a timestamp. ``None`` keeps file order."""

    skill_separator: str | None = None
    """If set, the skill column is split on this string into several skills."""

    question_parts: tuple[str, ...] = ()
    """Extra columns joined with ``question`` to make a unique question ID,
    for datasets where the question column alone repeats across problems."""

    read_csv_kwargs: tuple[tuple[str, object], ...] = ()
    """Extra keyword arguments for :func:`pandas.read_csv`, such as ``sep``."""


PRESETS: dict[str, CsvFormat] = {
    # Add your dataset here, for example:
    #
    # "my-dataset": CsvFormat(
    #     student="user_id",
    #     question="problem_id",
    #     skill="skill_name",
    #     correct="correct",
    #     order="timestamp",
    #     skill_separator="~~",
    # ),
}


def load_csv(path: str, fmt: CsvFormat) -> pd.DataFrame:
    """Read a CSV and return it as a standard table."""
    raw = pd.read_csv(path, low_memory=False, **dict(fmt.read_csv_kwargs))
    return from_dataframe(raw, fmt)


def from_dataframe(raw: pd.DataFrame, fmt: CsvFormat) -> pd.DataFrame:
    """Convert an already loaded table into a standard table."""
    needed = [fmt.student, fmt.question, fmt.skill, fmt.correct, *fmt.question_parts]
    if fmt.order:
        needed.append(fmt.order)
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise ValueError(f"Columns not found in data: {missing}")

    raw = raw.dropna(subset=needed)

    question = raw[fmt.question].astype(str)
    for part in fmt.question_parts:
        question = raw[part].astype(str) + "::" + question

    if fmt.skill_separator:
        skills = (
            raw[fmt.skill]
            .astype(str)
            .map(lambda s: [k.strip() for k in s.split(fmt.skill_separator) if k.strip()])
        )
    else:
        skills = raw[fmt.skill].astype(str).map(lambda s: [s])

    table = pd.DataFrame(
        {
            "student_id": raw[fmt.student].astype(str),
            "question_id": question,
            "skills": skills,
            "correct": raw[fmt.correct],
        }
    )
    if fmt.order:
        table["order"] = raw[fmt.order]
    return table.reset_index(drop=True)
