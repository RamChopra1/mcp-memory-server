"""Turn per-question results into tables with 95% bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .generator import QUESTION_TYPES
from .runner import CONDITIONS, QuestionResult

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
    lines += _table("All questions", results, conditions)
    for qtype in QUESTION_TYPES:
        subset = [r for r in results if r.type == qtype]
        if subset:
            lines += _table(f"Question type: {qtype}", subset, conditions)
    return "\n".join(lines)
