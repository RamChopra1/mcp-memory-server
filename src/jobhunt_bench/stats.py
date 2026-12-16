"""Paired significance tests for two conditions scored on the same questions.

Pure functions (numpy and math only), so they can be checked by hand.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import comb

import numpy as np


@dataclass(frozen=True)
class PairedDifference:
    """Mean of ``a - b`` over questions, with a percentile interval from the bootstrap."""

    mean: float
    low: float
    high: float
    n: int


@dataclass(frozen=True)
class McNemar:
    """Exact McNemar test. ``a_only``: a right and b wrong; ``b_only``: the reverse."""

    p_value: float
    a_only: int
    b_only: int


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    groups: Sequence[str],
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> PairedDifference:
    """Paired cluster bootstrap of ``mean(a) - mean(b)``.

    ``a[i]`` and ``b[i]`` are the outcomes (0/1 or floats) of two conditions on question
    ``i``; ``groups[i]`` is the history it came from. Whole histories are resampled with
    replacement, because questions about one history are correlated; pairing is kept
    because a question's two outcomes always travel together.
    """
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.size == 0:
        raise ValueError("cannot compare zero questions")
    if not (x.size == y.size == len(groups)):
        raise ValueError("a, b and groups must have the same length")
    diff = x - y
    labels, index = np.unique(np.asarray(groups), return_inverse=True)
    sums = np.bincount(index, weights=diff, minlength=labels.size)
    counts = np.bincount(index, minlength=labels.size)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, labels.size, size=(n_resamples, labels.size))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return PairedDifference(float(diff.mean()), float(low), float(high), int(x.size))


def mcnemar_exact(a: Sequence[float], b: Sequence[float]) -> McNemar:
    """Exact two-sided McNemar test on paired right/wrong outcomes (value > 0.5 is right).

    Only discordant pairs carry information. Under the null each discordant pair is
    equally likely to favour either condition, so the smaller count is Binomial(n, 1/2)
    and ``p = min(1, 2 * P(X <= smaller))``. No discordant pairs gives ``p = 1``.
    """
    if len(a) != len(b):
        raise ValueError("a and b must have the same length")
    a_only = sum(1 for x, y in zip(a, b, strict=True) if x > 0.5 >= y)
    b_only = sum(1 for x, y in zip(a, b, strict=True) if y > 0.5 >= x)
    n = a_only + b_only
    if n == 0:
        return McNemar(1.0, 0, 0)
    tail = sum(comb(n, i) for i in range(min(a_only, b_only) + 1))
    return McNemar(min(1.0, 2 * tail / 2**n), a_only, b_only)
