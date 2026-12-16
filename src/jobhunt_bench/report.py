"""Turn per-question results into tables with 95% bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .generator import QUESTION_TYPES
from .runner import CONDITIONS, QuestionResult
from .stats import mcnemar_exact, paired_bootstrap

N_RESAMPLES = 2000


@dataclass(frozen=True)
class Estimate:
    mean: float
    low: float
    high: float
    n: int

    def __str__(self) -> str:
        return f"{self.mean:.2f} [{self.low:.2f}, {self.high:.2f}]"


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = N_RESAMPLES,
    confidence: float = 0.95,
    seed: int = 0,
    groups: Sequence[str] | None = None,
) -> Estimate:
    """Mean with a percentile bootstrap interval.

    Without ``groups`` each value is resampled on its own. With ``groups`` (one label per
    value, e.g. the history a question came from) whole groups are resampled: questions
    about one history are correlated, so resampling them independently gives intervals
    that are too narrow.
    """
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        raise ValueError("cannot estimate from zero values")
    rng = np.random.default_rng(seed)
    if groups is None:
        means = rng.choice(data, size=(n_resamples, data.size), replace=True).mean(axis=1)
    else:
        if len(groups) != data.size:
            raise ValueError("groups must have one label per value")
        labels, index = np.unique(np.asarray(groups), return_inverse=True)
        sums = np.bincount(index, weights=data, minlength=labels.size)
        counts = np.bincount(index, minlength=labels.size)
        picks = rng.integers(0, labels.size, size=(n_resamples, labels.size))
        means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return Estimate(float(data.mean()), float(low), float(high), int(data.size))


def _estimate(rows: list[QuestionResult], value: Callable[[QuestionResult], float | None]) -> str:
    present = [(r.history_id, v) for r in rows if (v := value(r)) is not None]
    if not present:
        return "n/a"
    groups, values = zip(*present, strict=True)
    return str(bootstrap_ci(values, groups=groups))


def _table(title: str, results: list[QuestionResult], conditions: list[str]) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "| mode | n | recall@1 | recall@5 | answer accuracy |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for name in conditions:
        rows = [r for r in results if r.condition == name]
        if not rows:
            continue
        lines.append(
            f"| {name} | {len(rows)} | {_estimate(rows, lambda r: r.recall_at_1)}"
            f" | {_estimate(rows, lambda r: r.recall_at_5)}"
            f" | {_estimate(rows, lambda r: float(r.correct))} |"
        )
    return [*lines, ""]


def render_report(results: list[QuestionResult]) -> str:
    """Markdown report: an overall table, then one table per question type."""
    if not results:
        raise ValueError("no results to report")
    known = list(CONDITIONS)
    conditions = [c for c in known if any(r.condition == c for r in results)]
    conditions += sorted({r.condition for r in results} - set(known))
    lines = [
        "# Memory benchmark results",
        "",
        "Each cell is the mean with a 95% bootstrap confidence interval "
        f"({N_RESAMPLES} resamples of whole histories, since questions about one history are "
        "correlated). recall@k is the fraction of the memories needed "
        "to answer that appear in the top k results; it is n/a for the no-memory baseline.",
        "",
    ]
    models = models_in(results)
    if len(models) > 1:
        lines += _cost_table(results, models, conditions)
    for model in models or [None]:
        subset_model = [r for r in results if model is None or getattr(r, "model", None) == model]
        heading = f"## Model: {model}\n" if len(models) > 1 else ""
        if heading:
            lines.append(heading)
        lines += _table("All questions", subset_model, conditions)
        for qtype in QUESTION_TYPES:
            subset = [r for r in subset_model if r.type == qtype]
            if subset:
                lines += _table(f"Question type: {qtype}", subset, conditions)
    return "\n".join(lines)


def _mean(values: list[float | int | None]) -> str:
    present = [v for v in values if v is not None]
    return f"{sum(present) / len(present):.0f}" if present else "n/a"


def _cost_table(results: list[QuestionResult], models: list[str], conditions: list[str]) -> list[str]:
    """Accuracy next to what it cost: mean latency, tokens and model calls per question."""
    lines = [
        "### Models compared",
        "",
        "| model | mode | answer accuracy | latency ms | prompt tokens | completion tokens | calls |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for model in models:
        for name in conditions:
            rows = [r for r in results if r.condition == name and getattr(r, "model", None) == model]
            if not rows:
                continue
            accuracy = _estimate(rows, lambda r: float(r.correct))
            lines.append(
                f"| {model} | {name} | {accuracy} | {_mean([getattr(r, 'latency_ms', None) for r in rows])}"
                f" | {_mean([getattr(r, 'prompt_tokens', None) for r in rows])}"
                f" | {_mean([getattr(r, 'completion_tokens', None) for r in rows])}"
                f" | {_mean([getattr(r, 'model_calls', None) for r in rows])} |"
            )
    return [*lines, ""]


def models_in(results: list[QuestionResult]) -> list[str]:
    """Model names recorded in the results (none for files written before v2)."""
    return sorted({m for r in results if (m := getattr(r, "model", None))})


def render_compare(results: list[QuestionResult], cond_a: str, cond_b: str, model: str | None = None) -> str:
    """Markdown table comparing two conditions on the same questions (paired).

    Rows are matched on ``(history_id, question_id)``. The difference is A - B with a
    paired cluster-bootstrap 95% interval; the p-value is McNemar's exact test.
    """
    models = models_in(results)
    if model is not None:
        if model not in models:
            raise ValueError(f"no results for model {model!r} (have: {', '.join(models) or 'none recorded'})")
        results = [r for r in results if getattr(r, "model", None) == model]
    elif len(models) > 1:
        raise ValueError(f"results hold several models ({', '.join(models)}); choose one with --model")
    present = {r.condition for r in results}
    for name in (cond_a, cond_b):
        if name not in present:
            raise ValueError(f"condition {name!r} not found in results (have: {', '.join(sorted(present))})")
    by_a = {(r.history_id, r.question_id): r for r in results if r.condition == cond_a}
    by_b = {(r.history_id, r.question_id): r for r in results if r.condition == cond_b}
    keys = sorted(by_a.keys() & by_b.keys())
    if not keys:
        raise ValueError(f"conditions {cond_a!r} and {cond_b!r} share no questions")
    pairs = [(by_a[k], by_b[k]) for k in keys]

    lines = [
        f"# {cond_a} vs {cond_b}" + (f" ({model})" if model else ""),
        "",
        f"Paired on the same questions. Difference is {cond_a} minus {cond_b} with a 95% paired "
        f"cluster-bootstrap interval ({N_RESAMPLES} resamples of whole histories); p is McNemar's "
        f"exact two-sided test. `{cond_a} only` counts questions only {cond_a} got right.",
        "",
        f"| questions | n | acc {cond_a} | acc {cond_b} | difference [95% CI] | McNemar p"
        f" | {cond_a} only | {cond_b} only |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    subsets: list[tuple[str, list[tuple[QuestionResult, QuestionResult]]]] = [("all", pairs)]
    for qtype in QUESTION_TYPES:
        sub = [p for p in pairs if p[0].type == qtype]
        if sub:
            subsets.append((qtype, sub))
    for label, sub in subsets:
        x = [float(pa.correct) for pa, _ in sub]
        y = [float(pb.correct) for _, pb in sub]
        diff = paired_bootstrap(x, y, [pa.history_id for pa, _ in sub], n_resamples=N_RESAMPLES)
        test = mcnemar_exact(x, y)
        lines.append(
            f"| {label} | {len(sub)} | {sum(x) / len(x):.2f} | {sum(y) / len(y):.2f}"
            f" | {diff.mean:+.2f} [{diff.low:+.2f}, {diff.high:+.2f}] | {test.p_value:.4f}"
            f" | {test.a_only} | {test.b_only} |"
        )
    return "\n".join([*lines, ""])
