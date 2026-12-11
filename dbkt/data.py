"""Turning a table of student answers into model inputs.

Every dataset is first converted (see :mod:`dbkt.adapters`) into one standard
table with these columns:

==============  ==============================================================
``student_id``  Any hashable ID for the student.
``question_id`` Any hashable ID for the question (or step).
``skills``      A list of skill names the question exercises (at least one).
``correct``     1 if the student's first attempt was correct, else 0.
``order``       Optional. Anything sortable (timestamp, row number) giving the
                order of a student's answers. Without it, table order is used.
==============  ==============================================================

:func:`prepare` turns that table into index mappings, a Q-matrix and one
sequence per student.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import pandas as pd
import torch

REQUIRED_COLUMNS = ("student_id", "question_id", "skills", "correct")


@dataclass
class StudentSequence:
    """One student's answers, in order."""

    student_idx: int
    questions: torch.Tensor  # (T,) long
    answers: torch.Tensor  # (T,) float, 0/1

    def __len__(self) -> int:
        return len(self.answers)


@dataclass
class Mappings:
    """Raw IDs to model indices. Saved with checkpoints so inference can reuse them."""

    student: dict = field(default_factory=dict)
    question: dict = field(default_factory=dict)
    skill: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        # JSON object keys must be strings.
        return {
            name: {str(k): v for k, v in mapping.items()}
            for name, mapping in (
                ("student", self.student),
                ("question", self.question),
                ("skill", self.skill),
            )
        }

    @classmethod
    def from_dict(cls, data: dict) -> Mappings:
        return cls(student=data["student"], question=data["question"], skill=data["skill"])


@dataclass
class PreparedData:
    mappings: Mappings
    q_matrix: torch.Tensor  # (num_questions, num_skills)
    sequences: list[StudentSequence]

    @property
    def num_students(self) -> int:
        return len(self.mappings.student)

    @property
    def num_questions(self) -> int:
        return len(self.mappings.question)

    @property
    def num_skills(self) -> int:
        return len(self.mappings.skill)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check a standard table and drop rows with missing values."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Table is missing required columns {missing}. "
            "Convert your dataset with an adapter from dbkt.adapters first."
        )

    df = df.dropna(subset=list(REQUIRED_COLUMNS)).copy()
    df = df[df["skills"].map(len) > 0]

    bad = ~df["correct"].isin([0, 1])
    if bad.any():
        raise ValueError(
            f"'correct' must be 0 or 1; found {sorted(df.loc[bad, 'correct'].unique())[:5]}"
        )
    df["correct"] = df["correct"].astype(float)
    return df


def sortable_order(order: pd.Series) -> pd.Series:
    """Make an order column sort chronologically.

    Numbers and datetimes are kept as they are. Text is read as numbers if
    possible, otherwise as dates, so that ``"5/27/2026"`` sorts as a date
    rather than as a string.
    """
    if pd.api.types.is_numeric_dtype(order) or pd.api.types.is_datetime64_any_dtype(order):
        return order

    as_numbers = pd.to_numeric(order, errors="coerce")
    if as_numbers.notna().all():
        return as_numbers

    as_dates = pd.to_datetime(order, errors="coerce", format="mixed")
    unparsed = order[as_dates.isna() & order.notna()]
    if len(unparsed):
        raise ValueError(
            "The order column must hold numbers or dates; could not read "
            f"{unparsed.astype(str).unique()[:3].tolist()}"
        )
    return as_dates


def prepare(df: pd.DataFrame, min_sequence_length: int = 2) -> PreparedData:
    """Build mappings, the Q-matrix and per-student sequences from a standard table.

    Students with fewer than ``min_sequence_length`` answers keep an index (so
    their IDs stay valid) but get no training sequence.
    """
    df = validate(df)
    if "order" in df.columns:
        df["order"] = sortable_order(df["order"])
        df = df.sort_values(["student_id", "order"], kind="stable")
    df = df.reset_index(drop=True)

    mappings = Mappings(
        student={s: i for i, s in enumerate(df["student_id"].unique())},
        question={q: i for i, q in enumerate(df["question_id"].unique())},
        skill={k: i for i, k in enumerate(df["skills"].explode().unique())},
    )

    pairs = df[["question_id", "skills"]].explode("skills").drop_duplicates()
    q_matrix = torch.zeros(len(mappings.question), len(mappings.skill))
    q_matrix[
        pairs["question_id"].map(mappings.question).values,
        pairs["skills"].map(mappings.skill).values,
    ] = 1.0

    question_idx = df["question_id"].map(mappings.question)
    sequences = []
    for student_id, rows in df.groupby("student_id", sort=False):
        if len(rows) < min_sequence_length:
            continue
        sequences.append(
            StudentSequence(
                student_idx=mappings.student[student_id],
                questions=torch.tensor(question_idx[rows.index].values, dtype=torch.long),
                answers=torch.tensor(rows["correct"].values, dtype=torch.float),
            )
        )

    return PreparedData(mappings=mappings, q_matrix=q_matrix, sequences=sequences)


def split_by_student(
    sequences: list[StudentSequence], train_fraction: float = 0.8, seed: int = 42
) -> tuple[list[StudentSequence], list[StudentSequence]]:
    """Shuffle students and split them into train and test sets.

    Test students are never seen in training, so evaluation measures how well
    the model adapts to a new student.
    """
    shuffled = list(sequences)
    random.Random(seed).shuffle(shuffled)
    cut = int(len(shuffled) * train_fraction)
    return shuffled[:cut], shuffled[cut:]
