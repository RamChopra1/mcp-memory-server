"""``jobhunt-bench``: generate a dataset, run the ablations, print the report."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from pydantic import TypeAdapter

from jobhunt_mcp.embedders import EMBEDDER_CHOICES, make_embedder

from .fake_llm import FakeModel
from .generator import Dataset, generate
from .llm import Model, OpenAICompatModel
from .report import render_report
from .runner import (
    CONDITIONS,
    DEFAULT_RECENCY_DAYS,
    QuestionResult,
    ask_one,
    is_correct,
    run_condition,
)

DEFAULT_DATA = "bench_out/dataset.json"
DEFAULT_RESULTS = "bench_out/results.json"
_RESULTS = TypeAdapter(list[QuestionResult])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jobhunt-bench", description="Memory recall benchmark.")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write a seeded synthetic dataset")
    gen.add_argument("--n", type=int, default=100, help="number of histories (about 9 questions each)")
    gen.add_argument("--seed", type=int, default=1)
    gen.add_argument("--out", default=DEFAULT_DATA)

    run = sub.add_parser("run", help="run one retrieval condition, or all of them")
    run.add_argument("--mode", choices=[*CONDITIONS, "all"], default="all")
    run.add_argument("--data", default=DEFAULT_DATA)
    run.add_argument("--out", default=DEFAULT_RESULTS, help="results are merged into this file")
    run.add_argument("--embedder", choices=EMBEDDER_CHOICES, default="fake")
    run.add_argument(
        "--model",
        choices=("fake", "openai"),
        default="fake",
        help="fake = scripted offline reader; openai = $LLM_BASE_URL/$LLM_MODEL endpoint",
    )
    run.add_argument(
        "--recency-days",
        type=float,
        default=DEFAULT_RECENCY_DAYS,
        help="time constant for the hybrid-recency condition",
    )

    res = sub.add_parser(
        "rescore", help="re-grade saved predictions with the current answer checker (no model calls)"
    )
    res.add_argument("--data", default=DEFAULT_DATA)
    res.add_argument("--results", default=DEFAULT_RESULTS)
    res.add_argument(
        "--show-wrong", type=int, default=5, metavar="N", help="print N wrong answers per question type"
    )
    res.add_argument("--mode", choices=list(CONDITIONS), help="only show wrong answers from this condition")

    ask = sub.add_parser("ask", help="answer one question and print the whole model exchange")
    ask.add_argument("--data", default=DEFAULT_DATA)
    ask.add_argument("--history", type=int, default=0, help="index of the history in the dataset")
    ask.add_argument("--question", type=int, default=0, help="index of the question in that history")
    ask.add_argument("--mode", choices=list(CONDITIONS), default="keyword")
    ask.add_argument("--embedder", choices=EMBEDDER_CHOICES, default="none")
    ask.add_argument("--model", choices=("fake", "openai"), default="openai")

    rep = sub.add_parser("report", help="print the results table (markdown)")
    rep.add_argument("--results", default=DEFAULT_RESULTS)
    rep.add_argument("--out", help="also write the report to this file")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "generate":
        return _generate(args)
    if args.command == "run":
        return _run(args)
    if args.command == "rescore":
        return _rescore(args)
    if args.command == "ask":
        return _ask(args)
    return _report(args)


def _generate(args: argparse.Namespace) -> int:
    dataset = generate(args.n, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dataset.model_dump_json(indent=1))
    questions = sum(len(h.questions) for h in dataset.histories)
    print(f"Wrote {args.n} histories, {questions} questions to {out}")
    return 0


def _run(args: argparse.Namespace) -> int:
    dataset = Dataset.model_validate_json(Path(args.data).read_text())
    model: Model = FakeModel() if args.model == "fake" else OpenAICompatModel()
    embedder = make_embedder(args.embedder)
    names = list(CONDITIONS) if args.mode == "all" else [args.mode]

    out = Path(args.out)
    kept = _RESULTS.validate_json(out.read_bytes()) if out.exists() else []
    kept = [r for r in kept if r.condition not in names]  # re-running a condition replaces it
    fresh: list[QuestionResult] = []
    for name in names:
        condition = CONDITIONS[name]
        if condition.recency_days is not None:
            condition = dataclasses.replace(condition, recency_days=args.recency_days)
        print(f"running {name} ...", file=sys.stderr)
        fresh.extend(run_condition(dataset, condition, model, embedder))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(_RESULTS.dump_json([*kept, *fresh], indent=1))
    print(f"Wrote {len(fresh)} results for {', '.join(names)} to {out}")
    return 0


def _rescore(args: argparse.Namespace) -> int:
    dataset = Dataset.model_validate_json(Path(args.data).read_text())
    gold = {(h.id, q.id): (q.question, q.answer) for h in dataset.histories for q in h.questions}
    path = Path(args.results)
    results = _RESULTS.validate_json(path.read_bytes())
    changed = 0
    shown: dict[str, int] = {}
    for r in results:
        question, answer = gold[(r.history_id, r.question_id)]
        correct = is_correct(r.prediction, answer)
        changed += correct != r.correct
        r.correct = correct
        wanted = r.condition == args.mode if args.mode else r.condition != "none"
        if not correct and wanted and shown.get(r.type, 0) < args.show_wrong:
            shown[r.type] = shown.get(r.type, 0) + 1
            print(f"[{r.type}/{r.condition}] {question}\n  gold: {answer}\n  said: {r.prediction!r}")
            if r.searches is None:
                print("  searched: not recorded (run this condition again to record searches)")
            elif not r.searches:
                print("  searched: nothing (the model answered without calling recall_memory)")
            for s in r.searches or []:
                top = s.found[0] if s.found else "(no memories found)"
                print(f"  searched: {s.query!r} -> {len(s.found)} hits, top: {top!r}")
    path.write_bytes(_RESULTS.dump_json(results, indent=1))
    print(f"Re-graded {len(results)} results, {changed} changed; wrote {path}")
    return 0


def _ask(args: argparse.Namespace) -> int:
    dataset = Dataset.model_validate_json(Path(args.data).read_text())
    history = dataset.histories[args.history]
    question = history.questions[args.question]
    model: Model = FakeModel() if args.model == "fake" else OpenAICompatModel()
    result = ask_one(history, question, CONDITIONS[args.mode], model, make_embedder(args.embedder))
    for message in getattr(model, "last_messages", []):
        print(json.dumps(message, ensure_ascii=False))
    for search in result.searches or []:
        print(f"searched {search.query!r} -> {search.found[:2]}")
    verdict = "right" if result.correct else "wrong"
    print(f"\nQ: {question.question}\ngold: {question.answer}\nsaid: {result.prediction!r} ({verdict})")
    return 0


def _report(args: argparse.Namespace) -> int:
    results = _RESULTS.validate_json(Path(args.results).read_bytes())
    text = render_report(results)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
