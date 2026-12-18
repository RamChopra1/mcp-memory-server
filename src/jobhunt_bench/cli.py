"""``jobhunt-bench``: generate a dataset, run the ablations, print the report."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from pydantic import TypeAdapter

from jobhunt_mcp.embedders import EMBEDDER_CHOICES, make_embedder
from jobhunt_mcp.extract import Extractor, make_extractor

from .fake_extractor import FakeExtractor
from .fake_llm import FakeModel
from .generator import Dataset, generate
from .llm import Model, OpenAICompatModel
from .report import render_compare, render_report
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
    gen.add_argument(
        "--split",
        choices=("dev", "test"),
        default="dev",
        help="dev = tune on this; test = disjoint seed stream, for reported numbers",
    )
    gen.add_argument(
        "--difficulty",
        choices=("easy", "hard"),
        default="easy",
        help="hard = implicit/relative date updates and paraphrased questions",
    )
    gen.add_argument(
        "--long",
        action="store_true",
        help="20 companies, 12 sessions and extra distractors: 500+ statements per history",
    )

    run = sub.add_parser("run", help="run one retrieval condition, or all of them")
    run.add_argument("--mode", choices=[*CONDITIONS, "all"], default="all")
    run.add_argument("--data", default=DEFAULT_DATA)
    run.add_argument("--out", default=DEFAULT_RESULTS, help="results are merged into this file")
    run.add_argument(
        "--resume",
        action="store_true",
        help="keep histories already finished for this model and condition, run only the rest",
    )
    run.add_argument("--embedder", choices=EMBEDDER_CHOICES, default="fake")
    run.add_argument(
        "--extractor",
        choices=("fake", "ollama", "none"),
        default="fake",
        help="fact extractor for the hybrid-extract condition (fake = regex stand-in, offline)",
    )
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
    rep.add_argument(
        "--compare",
        nargs=2,
        metavar=("A", "B"),
        help="paired comparison of two conditions: difference with CI, McNemar p",
    )
    rep.add_argument("--model", help="with --compare: only results from this model name")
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
    dataset = generate(args.n, args.seed, split=args.split, difficulty=args.difficulty, long=args.long)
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
    extractor: Extractor | None = (
        FakeExtractor() if args.extractor == "fake" else make_extractor(args.extractor)
    )
    names = list(CONDITIONS) if args.mode == "all" else [args.mode]
    model_name = getattr(model, "name", "fake")

    check = getattr(model, "check", None)
    if check is not None:
        check()  # server up, model pulled and loaded, before any timing starts

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = _RESULTS.validate_json(out.read_bytes()) if out.exists() else []
    mine = [r for r in existing if r.condition in names and r.model == model_name]
    # Re-running a condition replaces it for this model only; other models' results stay.
    # With --resume, histories already finished for this model and condition are kept and skipped.
    kept = [r for r in existing if r not in mine] + (mine if args.resume else [])
    fresh: list[QuestionResult] = []

    def save(batch: list[QuestionResult]) -> None:
        fresh.extend(batch)
        out.write_bytes(_RESULTS.dump_json([*kept, *fresh], indent=1))
        if batch:
            right = sum(r.correct for r in batch)
            print(f"  saved {batch[0].history_id}: {right}/{len(batch)} right", file=sys.stderr)

    for name in names:
        condition = CONDITIONS[name]
        if condition.recency_days is not None:
            condition = dataclasses.replace(condition, recency_days=args.recency_days)
        done = {r.history_id for r in mine if r.condition == name} if args.resume else set()
        left = len(dataset.histories) - len(done)
        print(f"running {name} ({left} of {len(dataset.histories)} histories to go) ...", file=sys.stderr)
        run_condition(dataset, condition, model, embedder, extractor, skip=done, on_history=save)

    save([])
    print(f"Wrote {len(fresh)} new results for {', '.join(names)} to {out}")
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
    if args.compare:
        try:
            text = render_compare(results, args.compare[0], args.compare[1], args.model)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    else:
        text = render_report(results)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
