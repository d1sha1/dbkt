import math

import pandas as pd
import pytest
import torch

import dbkt
from dbkt.adapters import CsvFormat, from_dataframe
from dbkt.data import prepare, split_by_student
from dbkt.synthetic import simulate
from dbkt.training import evaluate_online, train


def small_table():
    return pd.DataFrame(
        {
            "student_id": ["a", "a", "a", "b", "b", "c"],
            "question_id": ["q1", "q2", "q3", "q1", "q3", "q2"],
            "skills": [["add"], ["add", "sub"], ["sub"], ["add"], ["sub"], ["add", "sub"]],
            "correct": [1, 0, 1, 0, 1, 1],
            "order": [3, 1, 2, 1, 2, 1],
        }
    )


# ---- data ----


def test_prepare_builds_multi_skill_q_matrix():
    data = prepare(small_table())
    add, sub = data.mappings.skill["add"], data.mappings.skill["sub"]
    q2 = data.mappings.question["q2"]
    assert data.q_matrix.shape == (3, 2)
    assert data.q_matrix[q2, add] == 1 and data.q_matrix[q2, sub] == 1
    assert data.q_matrix.sum() == 4


def test_prepare_orders_answers_and_skips_short_sequences():
    data = prepare(small_table(), min_sequence_length=2)
    by_student = {s.student_idx: s for s in data.sequences}
    a = by_student[data.mappings.student["a"]]
    q = data.mappings.question
    assert a.questions.tolist() == [q["q2"], q["q3"], q["q1"]]
    assert a.answers.tolist() == [0.0, 1.0, 1.0]
    # "c" has one answer: kept in the mappings, but no sequence.
    assert "c" in data.mappings.student
    assert len(data.sequences) == 2


def test_text_timestamps_sort_as_dates_not_strings():
    table = small_table()
    # As strings, "10/1" < "9/1"; as dates, 9/1 comes first.
    table["order"] = ["10/1/2026", "9/1/2026", "9/15/2026", "1/2/2026", "1/3/2026", "1/1/2026"]
    data = prepare(table)
    a = next(s for s in data.sequences if s.student_idx == data.mappings.student["a"])
    q = data.mappings.question
    assert a.questions.tolist() == [q["q2"], q["q3"], q["q1"]]


def test_unreadable_order_column_is_rejected():
    table = small_table()
    table["order"] = ["early", "late", "x", "y", "z", "w"]
    with pytest.raises(ValueError, match="numbers or dates"):
        prepare(table)


def test_prepare_rejects_non_binary_correct():
    table = small_table()
    table.loc[0, "correct"] = 2
    with pytest.raises(ValueError, match="0 or 1"):
        prepare(table)


def test_split_is_deterministic_and_complete():
    data = prepare(simulate(num_students=30, seed=1))
    train_a, test_a = split_by_student(data.sequences, seed=7)
    train_b, test_b = split_by_student(data.sequences, seed=7)
    assert [s.student_idx for s in train_a] == [s.student_idx for s in train_b]
    assert len(train_a) + len(test_a) == len(data.sequences)
    assert not {s.student_idx for s in train_a} & {s.student_idx for s in test_a}


# ---- adapters ----


def test_csv_format_splits_skills_and_combines_question_parts():
    raw = pd.DataFrame(
        {
            "user": [1, 1],
            "problem": ["P1", "P2"],
            "step": ["R1C1", "R1C1"],
            "kc": ["add~~sub", "add"],
            "ok": [1, 0],
        }
    )
    fmt = CsvFormat(
        student="user",
        question="step",
        skill="kc",
        correct="ok",
        skill_separator="~~",
        question_parts=("problem",),
    )
    table = from_dataframe(raw, fmt)
    assert table["skills"].tolist() == [["add", "sub"], ["add"]]
    assert table["question_id"].nunique() == 2


def test_csv_format_reports_missing_columns():
    with pytest.raises(ValueError, match="not found"):
        from_dataframe(pd.DataFrame({"x": [1]}), CsvFormat("a", "b", "c", "d"))


# ---- model ----


def make_model():
    data = prepare(small_table())
    return dbkt.DBKT(data.num_skills, data.num_students, data.q_matrix), data


def test_predictions_are_probabilities():
    model, data = make_model()
    seq = data.sequences[0]
    p = model(torch.tensor(seq.student_idx), seq.questions, seq.answers)
    assert p.shape == (len(seq),)
    assert torch.all((p > 0) & (p < 1))


def test_prediction_does_not_see_its_own_answer():
    model, data = make_model()
    seq = data.sequences[0]
    student = torch.tensor(seq.student_idx)
    flipped = seq.answers.clone()
    flipped[-1] = 1 - flipped[-1]
    p1 = model(student, seq.questions, seq.answers)
    p2 = model(student, seq.questions, flipped)
    assert torch.allclose(p1, p2)


def test_correct_answer_raises_knowledge():
    model, data = make_model()
    student = torch.tensor(0)
    q = torch.tensor([data.mappings.question["q1"]])
    add = data.mappings.skill["add"]
    right = model.knowledge_state(student, q, torch.tensor([1.0])).knowledge[add]
    wrong = model.knowledge_state(student, q, torch.tensor([0.0])).knowledge[add]
    assert right > wrong


# ---- training, evaluation, checkpoints ----


def test_training_reduces_loss_and_beats_chance():
    torch.manual_seed(0)
    data = prepare(simulate(num_students=120, seed=3))
    train_set, test_set = split_by_student(data.sequences)
    model = dbkt.DBKT(data.num_skills, data.num_students, data.q_matrix)

    losses = train(model, train_set, epochs=30, lr=0.05, batch_size=16)
    assert losses[-1] < losses[0]

    result = evaluate_online(model, test_set, adapt_steps=1)
    assert result.auc > 0.6
    assert 0 <= result.accuracy <= 1
    assert not math.isnan(result.position_auc[0][1]) or result.position_auc[0][0] > 0


def test_checkpoint_round_trip(tmp_path):
    model, data = make_model()
    with torch.no_grad():
        model.skill_prior.add_(0.3)
    dbkt.save(tmp_path, model, data.mappings, metadata={"epochs": 1})

    loaded, mappings = dbkt.load(tmp_path)
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, loaded.state_dict()[name]), name
    assert mappings.skill == {str(k): v for k, v in data.mappings.skill.items()}
