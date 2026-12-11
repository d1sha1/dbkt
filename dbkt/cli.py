"""Command-line interface: ``python -m dbkt train ...`` and ``python -m dbkt simulate ...``."""

from __future__ import annotations

import argparse
import sys

import torch

from . import adapters, checkpoint
from .data import prepare, split_by_student
from .model import DBKT
from .synthetic import simulate
from .training import evaluate_online, format_evaluation, format_student_states, train


def _add_data_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("data")
    source = group.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="CSV file with one row per answer")
    source.add_argument(
        "--synthetic", action="store_true", help="use simulated students instead of a file"
    )
    group.add_argument(
        "--preset", choices=sorted(adapters.PRESETS), help="named column format from dbkt.adapters"
    )
    group.add_argument("--student-col", default="student_id")
    group.add_argument("--question-col", default="question_id")
    group.add_argument("--skill-col", default="skills")
    group.add_argument("--correct-col", default="correct")
    group.add_argument("--order-col", help="column giving answer order, e.g. a timestamp")
    group.add_argument("--skill-sep", help="split the skill column on this string")
    group.add_argument(
        "--question-parts",
        nargs="*",
        default=[],
        help="extra columns combined with the question column to make IDs unique",
    )


def _load_table(args: argparse.Namespace):
    if args.synthetic:
        return simulate(seed=args.seed)
    if args.preset:
        fmt = adapters.PRESETS[args.preset]
    else:
        fmt = adapters.CsvFormat(
            student=args.student_col,
            question=args.question_col,
            skill=args.skill_col,
            correct=args.correct_col,
            order=args.order_col,
            skill_separator=args.skill_sep,
            question_parts=tuple(args.question_parts),
        )
    return adapters.load_csv(args.data, fmt)


def cmd_train(args: argparse.Namespace) -> None:
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    torch.manual_seed(args.seed)

    data = prepare(_load_table(args), min_sequence_length=args.min_length)
    train_set, test_set = split_by_student(data.sequences, args.train_fraction, args.seed)
    print(
        f"{data.num_questions} questions, {data.num_skills} skills, "
        f"{data.num_students} students ({len(train_set)} train, {len(test_set)} test)"
    )

    model = DBKT(data.num_skills, data.num_students, data.q_matrix)

    def log(epoch: int, loss: float) -> None:
        if (epoch + 1) % args.log_every == 0 or epoch == 0:
            print(f"epoch {epoch + 1:>4}/{args.epochs}  loss {loss:.4f}")

    train(
        model,
        train_set,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        device=device,
        on_epoch_end=log,
    )

    if args.out:
        settings = {k: v for k, v in vars(args).items() if k != "func"}
        checkpoint.save(args.out, model, data.mappings, metadata=settings)
        print(f"Saved checkpoint to {args.out}")

    if args.no_eval or not test_set:
        return

    print()
    result = evaluate_online(
        model, test_set, adapt_steps=args.adapt_steps, adapt_lr=args.adapt_lr, device=device
    )
    print(format_evaluation(result))
    print()
    print(format_student_states(model, test_set, data.mappings, device=device))


def cmd_simulate(args: argparse.Namespace) -> None:
    table = simulate(
        num_students=args.students,
        num_skills=args.skills,
        num_questions=args.questions,
        seed=args.seed,
    )
    table["skills"] = table["skills"].map("~~".join)
    table.to_csv(args.out, index=False)
    print(
        f"Wrote {len(table)} answers to {args.out}. Train on it with:\n"
        f"  python -m dbkt train --data {args.out} --order-col order --skill-sep '~~'"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dbkt", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train a model, save it and evaluate it")
    _add_data_args(p)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument(
        "--batch-size",
        type=int,
        help="students per optimizer step (default: all, i.e. one step per epoch)",
    )
    p.add_argument("--min-length", type=int, default=2, help="shortest sequence to train on")
    p.add_argument("--train-fraction", type=float, default=0.8)
    p.add_argument("--adapt-steps", type=int, default=5, help="per-answer adaptation steps")
    p.add_argument("--adapt-lr", type=float, default=0.01)
    p.add_argument("--no-eval", action="store_true", help="skip online evaluation")
    p.add_argument("--out", help="directory to save the checkpoint in")
    p.add_argument("--device", default="auto", help="cpu, cuda, mps or auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=10)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("simulate", help="write a CSV of simulated students")
    p.add_argument("--out", default="synthetic.csv")
    p.add_argument("--students", type=int, default=200)
    p.add_argument("--skills", type=int, default=5)
    p.add_argument("--questions", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_simulate)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
