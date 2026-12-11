"""Simulated students, for trying the model without downloading a dataset.

Students are generated from a BKT process with the same ingredients as DBKT
(per-student prior and learn rate, fatigue, forgetting, multi-skill
questions), so a correctly working model should beat chance clearly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate(
    num_students: int = 200,
    num_skills: int = 5,
    num_questions: int = 40,
    answers_per_student: tuple[int, int] = (15, 40),
    multi_skill_fraction: float = 0.2,
    seed: int = 0,
) -> pd.DataFrame:
    """Return a standard table (see :mod:`dbkt.data`) of simulated answers."""
    rng = np.random.default_rng(seed)
    skills = [f"skill_{k}" for k in range(num_skills)]

    question_skills = []
    for _ in range(num_questions):
        n = 2 if (num_skills > 1 and rng.random() < multi_skill_fraction) else 1
        question_skills.append(sorted(rng.choice(num_skills, size=n, replace=False)))

    skill_prior = rng.uniform(0.1, 0.5, num_skills)
    skill_learn = rng.uniform(0.1, 0.3, num_skills)
    guess = rng.uniform(0.1, 0.25, num_skills)
    slip = rng.uniform(0.05, 0.15, num_skills)
    forget = rng.uniform(0.0, 0.05, num_skills)

    rows = []
    for s in range(num_students):
        ability = rng.normal(0, 0.8)
        fatigue = abs(rng.normal(0, 0.03))
        prior = np.clip(skill_prior + 0.15 * ability, 0.01, 0.99)
        mastered = rng.random(num_skills) < prior

        for t in range(rng.integers(*answers_per_student, endpoint=True)):
            q = rng.integers(num_questions)
            ks = question_skills[q]
            p_correct = np.mean([(1 - slip[k]) if mastered[k] else guess[k] for k in ks])
            correct = int(rng.random() < p_correct)
            rows.append(
                {
                    "student_id": f"student_{s}",
                    "question_id": f"q_{q}",
                    "skills": [skills[k] for k in ks],
                    "correct": correct,
                    "order": t,
                }
            )

            learn = np.clip(skill_learn + 0.05 * ability - fatigue * t, 0.0, 1.0)
            for k in ks:
                if mastered[k]:
                    mastered[k] = rng.random() >= forget[k]
                else:
                    mastered[k] = rng.random() < learn[k]

    return pd.DataFrame(rows)
