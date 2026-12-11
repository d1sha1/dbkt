"""Training DBKT and evaluating it online on unseen students."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score

from .data import Mappings, StudentSequence
from .model import DBKT


def train(
    model: DBKT,
    sequences: list[StudentSequence],
    epochs: int = 50,
    lr: float = 0.02,
    batch_size: int | None = None,
    device: torch.device | str = "cpu",
    on_epoch_end: Callable[[int, float], None] | None = None,
) -> list[float]:
    """Fit all model parameters with Adam on binary cross-entropy.

    Args:
        batch_size: Students per optimizer step. ``None`` uses every training
            student in one step per epoch (full-batch gradient descent).
        on_epoch_end: Called with ``(epoch, mean_loss)`` after each epoch.

    Returns:
        Mean per-student loss for each epoch.
    """
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCELoss()
    batch_size = batch_size or len(sequences)
    history = []

    for epoch in range(epochs):
        total = 0.0
        for start in range(0, len(sequences), batch_size):
            optimizer.zero_grad()
            for seq in sequences[start : start + batch_size]:
                answers = seq.answers.to(device)
                predictions = model(
                    torch.tensor(seq.student_idx, device=device),
                    seq.questions.to(device),
                    answers,
                )
                loss = loss_fn(predictions, answers)
                loss.backward()
                total += loss.item()
            optimizer.step()

        mean_loss = total / max(len(sequences), 1)
        history.append(mean_loss)
        if on_epoch_end:
            on_epoch_end(epoch, mean_loss)

    return history


@dataclass
class EvaluationResult:
    auc: float
    accuracy: float
    num_predictions: int
    position_auc: dict[int, tuple[int, float]] = field(default_factory=dict)
    """Sequence position -> (number of samples, AUC) for answers at that position."""


def _safe_auc(truths: np.ndarray, predictions: np.ndarray) -> float:
    if len(np.unique(truths)) < 2:
        return math.nan
    return float(roc_auc_score(truths, predictions))


def evaluate_online(
    model: DBKT,
    sequences: list[StudentSequence],
    adapt_steps: int = 5,
    adapt_lr: float = 0.01,
    device: torch.device | str = "cpu",
) -> EvaluationResult:
    """Evaluate on unseen students while adapting to them as they answer.

    For each step of each student, the model predicts the answer from the
    answers so far, then takes ``adapt_steps`` gradient steps on that student's
    own parameters (prior, learn, fatigue) using the revealed answer. Skill
    parameters stay fixed. This mirrors how the model is used live.

    Note that this updates the model's student parameters in place.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.student_parameters(), lr=adapt_lr)
    loss_fn = nn.BCELoss()

    predictions: list[float] = []
    truths: list[float] = []
    by_position: dict[int, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))

    for seq in sequences:
        student = torch.tensor(seq.student_idx, device=device)
        questions = seq.questions.to(device)
        answers = seq.answers.to(device)

        for t in range(len(seq)):
            prefix_q = questions[: t + 1]
            prefix_a = answers[: t + 1]
            truth = prefix_a[-1]

            with torch.no_grad():
                p = model(student, prefix_q, prefix_a)[-1].item()
            predictions.append(p)
            truths.append(truth.item())
            by_position[t][0].append(p)
            by_position[t][1].append(truth.item())

            for _ in range(adapt_steps):
                model.zero_grad()
                current = model(student, prefix_q, prefix_a)[-1]
                loss_fn(current.unsqueeze(0), truth.unsqueeze(0)).backward()
                optimizer.step()

    predictions_arr = np.array(predictions)
    truths_arr = np.array(truths)
    return EvaluationResult(
        auc=_safe_auc(truths_arr, predictions_arr),
        accuracy=float(accuracy_score(truths_arr, predictions_arr >= 0.5)),
        num_predictions=len(predictions),
        position_auc={
            t: (len(ts), _safe_auc(np.array(ts), np.array(ps)))
            for t, (ps, ts) in sorted(by_position.items())
        },
    )


def format_evaluation(result: EvaluationResult, max_positions: int = 15) -> str:
    lines = [
        "--- Online evaluation ---",
        f"AUC:         {result.auc:.4f}",
        f"Accuracy:    {result.accuracy:.4f}",
        f"Predictions: {result.num_predictions}",
        "",
        f"{'Position':<10} | {'Samples':>8} | {'AUC':>8}",
        "-" * 32,
    ]
    for t, (n, auc) in list(result.position_auc.items())[:max_positions]:
        auc_text = "n/a" if math.isnan(auc) else f"{auc:.4f}"
        lines.append(f"{t + 1:<10} | {n:>8} | {auc_text:>8}")
    return "\n".join(lines)


def format_student_states(
    model: DBKT,
    sequences: list[StudentSequence],
    mappings: Mappings,
    max_students: int = 5,
    device: torch.device | str = "cpu",
) -> str:
    """Knowledge and learn rate per skill at the end of each student's sequence."""
    student_names = {i: s for s, i in mappings.student.items()}
    skill_names = {i: k for k, i in mappings.skill.items()}

    lines = [
        "--- Knowledge and learn rate at end of sequence ---",
        f"{'Student':<12} | {'Skill':<40} | {'Knowledge':>9} | {'Learn':>7}",
        "-" * 78,
    ]
    with torch.no_grad():
        for seq in sequences[:max_students]:
            state = model.knowledge_state(
                torch.tensor(seq.student_idx, device=device),
                seq.questions.to(device),
                seq.answers.to(device),
            )
            label = str(student_names[seq.student_idx])[:12]
            for skill_idx in range(model.num_skills):
                lines.append(
                    f"{label:<12} | {str(skill_names[skill_idx])[:40]:<40} | "
                    f"{state.knowledge[skill_idx].item():>9.4f} | "
                    f"{state.learn_rate[skill_idx].item():>7.4f}"
                )
                label = ""
            lines.append("-" * 78)
    return "\n".join(lines)
