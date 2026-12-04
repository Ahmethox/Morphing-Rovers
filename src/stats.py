"""Small statistics helpers for comparing stochastic optimisers over several seeds."""

from __future__ import annotations

import itertools

import numpy as np


def mann_whitney_u(a, b) -> float:
    """U = number of pairs (a_i, b_j) with a_i < b_j; ties count 1/2. Time O(n m)."""
    return float(sum((x < y) + 0.5 * (x == y) for x in a for y in b))


def mann_whitney_p(a, b) -> float:
    """Exact two-sided p-value of the Mann-Whitney U test, by enumerating every split of the pooled sample.

    Under H0 (both samples come from the same distribution) every assignment of the pooled values to two
    groups of sizes n and m is equally likely; p = share of assignments whose U is at least as far from its
    mean n*m/2 as the observed U. A rank test: no normality assumption, valid for tiny samples.
    Time O(C(n+m, n) * n * m) — 252 splits for n = m = 5; space O(n + m).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.concatenate([a, b])
    n, mean = len(a), len(a) * len(b) / 2
    observed = abs(mann_whitney_u(a, b) - mean)
    hits = total = 0
    for idx in itertools.combinations(range(len(pooled)), n):
        mask = np.zeros(len(pooled), bool)
        mask[list(idx)] = True
        total += 1
        hits += abs(mann_whitney_u(pooled[mask], pooled[~mask]) - mean) >= observed - 1e-12
    return hits / total
