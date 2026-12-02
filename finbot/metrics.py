"""Retrieval metrics and latency statistics (pure functions, easy to test)."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the top-k results that are relevant.

    The denominator is k, not len(retrieved): if a narrow date range yields
    only 3 results, the 2 empty slots count as misses.
    """
    if k <= 0:
        return 0.0
    return sum(1 for pid in retrieved[:k] if pid in relevant) / k


def hit_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    return 1.0 if any(pid in relevant for pid in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str], k: int = 10) -> float:
    for i, pid in enumerate(retrieved[:k], start=1):
        if pid in relevant:
            return 1.0 / i
    return 0.0


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolation percentile (same as numpy's default method)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100
    lo, hi = math.floor(rank), math.ceil(rank)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)
