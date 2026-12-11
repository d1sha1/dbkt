"""The Dynamic Bayesian Knowledge Tracing (DBKT) model.

DBKT keeps the classic BKT update (prior, learn, guess, slip) and adds:

* per-skill forgetting,
* a multi-skill Q-matrix, so one question can exercise several skills,
* per-student offsets on the prior and the learn rate, and
* a per-student fatigue term that lowers the learn rate as a session goes on.

All parameters are stored as logits and passed through a sigmoid.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

_EPS = 1e-8


@dataclass
class KnowledgeState:
    """A student's state after a sequence of answers.

    Every tensor has one entry per skill.
    """

    knowledge: torch.Tensor
    """P(skill is mastered) after the last answer."""

    learn_rate: torch.Tensor
    """Learn rate at the next step, after fatigue."""


class DBKT(nn.Module):
    """Dynamic BKT with skill-level and student-level parameters.

    Args:
        num_skills: Number of distinct skills (columns of the Q-matrix).
        num_students: Number of distinct students (rows of the student embeddings).
        q_matrix: ``(num_questions, num_skills)`` tensor; a non-zero entry means the
            question exercises that skill, and its value weights the skill in the
            question's predicted probability.
    """

    def __init__(self, num_skills: int, num_students: int, q_matrix: torch.Tensor):
        super().__init__()

        self.register_buffer("q_matrix", q_matrix)

        # Skill-level logits.
        self.skill_prior = nn.Parameter(torch.zeros(num_skills))
        self.skill_learn = nn.Parameter(torch.full((num_skills,), -1.0))
        self.skill_guess = nn.Parameter(torch.full((num_skills,), -2.0))
        self.skill_slip = nn.Parameter(torch.full((num_skills,), -2.0))
        self.skill_forget = nn.Parameter(torch.full((num_skills,), -3.0))

        # Student-level offsets, starting at zero (the "average student").
        self.student_prior = nn.Embedding(num_students, 1)
        self.student_learn = nn.Embedding(num_students, 1)
        self.student_fatigue = nn.Embedding(num_students, 1)
        nn.init.zeros_(self.student_prior.weight)
        nn.init.zeros_(self.student_learn.weight)
        nn.init.zeros_(self.student_fatigue.weight)

    @property
    def num_skills(self) -> int:
        return self.skill_prior.shape[0]

    @property
    def num_students(self) -> int:
        return self.student_prior.num_embeddings

    def student_parameters(self) -> list[nn.Parameter]:
        """The per-student parameters, which are adapted at test time."""
        return [
            self.student_prior.weight,
            self.student_learn.weight,
            self.student_fatigue.weight,
        ]

    def forward(
        self,
        student_idx: torch.Tensor,
        question_sequence: torch.Tensor,
        answer_sequence: torch.Tensor,
    ) -> torch.Tensor:
        """Predict P(correct) for each step of one student's sequence.

        The prediction for step ``t`` uses only the answers before ``t``.

        Args:
            student_idx: 0-d long tensor with the student's index.
            question_sequence: ``(T,)`` long tensor of question indices.
            answer_sequence: ``(T,)`` float tensor of 0/1 answers.

        Returns:
            ``(T,)`` tensor of predicted probabilities.
        """
        predictions, _ = self._trace(student_idx, question_sequence, answer_sequence)
        return predictions

    def knowledge_state(
        self,
        student_idx: torch.Tensor,
        question_sequence: torch.Tensor,
        answer_sequence: torch.Tensor,
    ) -> KnowledgeState:
        """Run a student's sequence and return their state at the end of it."""
        _, state = self._trace(student_idx, question_sequence, answer_sequence)
        return state

    def _trace(
        self,
        student_idx: torch.Tensor,
        question_sequence: torch.Tensor,
        answer_sequence: torch.Tensor,
    ) -> tuple[torch.Tensor, KnowledgeState]:
        s_prior = self.student_prior(student_idx).squeeze()
        s_learn = self.student_learn(student_idx).squeeze()
        s_fatigue = self.student_fatigue(student_idx).squeeze()

        base_raw_learn = self.skill_learn + s_learn
        guess = torch.sigmoid(self.skill_guess)
        slip = torch.sigmoid(self.skill_slip)
        forget = torch.sigmoid(self.skill_forget)

        knowledge = torch.sigmoid(self.skill_prior + s_prior)
        predictions = []

        for t, (question_idx, answer) in enumerate(zip(question_sequence, answer_sequence)):
            learn = torch.sigmoid(base_raw_learn - s_fatigue * t)

            q_weights = self.q_matrix[question_idx]
            active = q_weights > 0

            p_correct = knowledge * (1 - slip) + (1 - knowledge) * guess

            weight_sum = q_weights.sum()
            if weight_sum > 0:
                predictions.append((p_correct * q_weights).sum() / weight_sum)
            else:
                predictions.append(torch.tensor(0.5, device=q_weights.device))

            # Bayesian posterior given the observed answer.
            if answer.item() == 1.0:
                posterior = knowledge * (1 - slip) / (p_correct + _EPS)
            else:
                p_incorrect = knowledge * slip + (1 - knowledge) * (1 - guess)
                posterior = knowledge * slip / (p_incorrect + _EPS)

            # Transition: mastered skills may be forgotten, unmastered ones learned.
            updated = posterior * (1 - forget) + (1 - posterior) * learn

            # Only the skills this question exercises are updated.
            knowledge = torch.where(active, updated, knowledge)

        next_learn = torch.sigmoid(base_raw_learn - s_fatigue * len(question_sequence))
        state = KnowledgeState(knowledge=knowledge, learn_rate=next_learn)
        return torch.stack(predictions), state
