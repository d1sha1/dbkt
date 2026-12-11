# DBKT: Dynamic Bayesian Knowledge Tracing

[![CI](https://github.com/d1sha1/dbkt/actions/workflows/ci.yml/badge.svg)](https://github.com/d1sha1/dbkt/actions/workflows/ci.yml)

A PyTorch implementation of Bayesian Knowledge Tracing (BKT), extended to model
**individual students**, **fatigue**, **forgetting** and **questions that use several skills**.
All parameters are learned end to end by gradient descent, and the model keeps
adapting to each new student as they answer.

It works with any dataset of student answers: you describe your columns once, and
the same model, training and evaluation code runs on it.

To turn a student's knowledge state into tailored tutoring feedback from an LLM, see the
companion package [dbkt-feedback](https://github.com/d1sha1/dbkt-feedback).

## The model

Classic BKT tracks, for each skill, the probability $P(L_t)$ that a student has
mastered it, using four parameters: prior, learn, guess and slip. DBKT keeps
that update and adds:

| Extension | What it does |
|---|---|
| **Forgetting** | A per-skill probability that a mastered skill is lost at each step. |
| **Multi-skill questions** | A Q-matrix links each question to one or more skills. The predicted probability of a correct answer is the Q-weighted average over its skills, and every skill it uses is updated. |
| **Student prior and learn rate** | Each student has offsets added to the skill-level prior and learn logits, so fast and slow learners are modelled separately. |
| **Fatigue** | Each student has a fatigue term that lowers their learn rate as the sequence goes on. |

For a question exercising skill $k$ at step $t$ for student $s$:

$$
\begin{aligned}
P(\text{correct}) &= P(L_t)\,(1-\text{slip}_k) + (1-P(L_t))\,\text{guess}_k \\
\text{learn}_{k,s,t} &= \sigma(\ell_k + \ell_s - f_s \cdot t) \\
P(L_{t+1}) &= P(L_t \mid \text{answer})\,(1-\text{forget}_k) + (1-P(L_t \mid \text{answer}))\,\text{learn}_{k,s,t}
\end{aligned}
$$

and the initial mastery is $P(L_0) = \sigma(\pi_k + \pi_s)$. Skills the question
doesn't use are left unchanged.

## Installation

```bash
git clone https://github.com/d1sha1/dbkt.git
cd dbkt
pip install -e ".[dev]"
```

Or install it straight into another project:

```bash
pip install git+https://github.com/d1sha1/dbkt.git
```

## Quick start

Try it on simulated students. No download is needed:

```bash
python -m dbkt train --synthetic --epochs 40 --batch-size 32 --out runs/synthetic
```

This trains the model, saves it to `runs/synthetic/`, then evaluates it on unseen
students and prints the AUC, accuracy, a per-position AUC table and each test
student's final knowledge per skill.

## Using your own dataset

Your data needs one row per answer, with columns for the student, the question,
the skill(s) and whether the first attempt was correct (0 or 1). Pass the column
names on the command line:

```bash
python -m dbkt train --data answers.csv \
    --student-col user_id \
    --question-col problem_id \
    --skill-col skill_name \
    --correct-col correct \
    --order-col timestamp \
    --skill-sep "~~" \
    --out runs/my-dataset
```

| Option | Use it when |
|---|---|
| `--order-col` | Rows aren't already in answer order for each student. Numbers, and dates or times in any common format, are sorted chronologically. |
| `--skill-sep` | One cell can list several skills, such as `"Addition~~Subtraction"`. |
| `--question-parts` | The question column isn't unique by itself. For example, step names that repeat across problems: `--question-parts problem_name`. |

If you use a dataset often, add it to `PRESETS` in [`dbkt/adapters.py`](dbkt/adapters.py)
and use `--preset <name>` instead of the column options.

Datasets are never committed to this repo; download them yourself and follow
their licence terms.

## Training and evaluation

```text
python -m dbkt train --help
```

| Option | Default | Meaning |
|---|---|---|
| `--epochs` | 50 | Passes over the training students. |
| `--lr` | 0.02 | Adam learning rate. |
| `--batch-size` | all | Students per optimizer step. The default is one step per epoch over every student. |
| `--train-fraction` | 0.8 | Share of students used for training. The rest are held out. |
| `--adapt-steps` | 5 | Gradient steps on a test student's own parameters after each answer. |
| `--adapt-lr` | 0.01 | Learning rate for those steps. |
| `--device` | auto | `cpu`, `cuda`, `mps`, or `auto`. |

**How evaluation works.** Students are split, so test students are never seen
in training. For each test student, at each step the model predicts the answer
from the answers so far. The answer is then revealed and the model takes a few
gradient steps on that student's prior, learn and fatigue parameters only.
This matches how the model is used live, where it gets to know a new student as
they work.

## Python API

```python
import torch
import dbkt
from dbkt.adapters import CsvFormat, load_csv

table = load_csv(
    "answers.csv",
    CsvFormat(
        student="user_id",
        question="problem_id",
        skill="skill_name",
        correct="correct",
    ),
)
data = dbkt.prepare(table)
train_set, test_set = dbkt.split_by_student(data.sequences)

model = dbkt.DBKT(data.num_skills, data.num_students, data.q_matrix)
dbkt.train(model, train_set, epochs=50)
dbkt.save("runs/my-model", model, data.mappings)

# Later, for example in a tutoring system:
model, mappings = dbkt.load("runs/my-model")
seq = test_set[0]
state = model.knowledge_state(torch.tensor(seq.student_idx), seq.questions, seq.answers)
state.knowledge  # P(mastered) per skill
state.learn_rate  # learn rate per skill at the next step, after fatigue
```

## Project layout

```text
dbkt/
  model.py       the DBKT model
  data.py        standard table -> Q-matrix, mappings, per-student sequences
  adapters.py    converting CSV datasets into the standard table
  training.py    training, online evaluation, reports
  checkpoint.py  saving and loading a model with its mappings
  synthetic.py   simulated students for testing
  cli.py         python -m dbkt ...
tests/
```

## Development

```bash
pip install -e ".[dev]" ruff
pytest          # tests
ruff check .    # lint
ruff format .   # format
```

## Licence

MIT. See [LICENSE](LICENSE).
