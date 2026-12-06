"""Small statistics helpers: exact tests for comparing optimisers over seeds (Mann-Whitney, unpaired) and
solutions over the same scenarios (sign test, paired)."""

from __future__ import annotations

import itertools
from functools import lru_cache
from math import comb

import numpy as np


def mann_whitney_u(a, b) -> float:
    """U = number of pairs (a_i, b_j) with a_i < b_j; ties count 1/2. Time O(n m)."""
    return float(sum((x < y) + 0.5 * (x == y) for x in a for y in b))


@lru_cache(maxsize=None)
def u_counts(n: int, m: int) -> tuple:
    """Number of the C(n+m, n) equally likely splits that give U = 0, 1, ..., n*m (no ties).

    Dynamic programming over the largest of the n + m values: if it belongs to the second sample it is
    larger than all n values of the first one and adds n pairs, otherwise it adds none, so
        f(n, m)[u] = f(n - 1, m)[u] + f(n, m - 1)[u - n],     f(0, m) = f(n, 0) = [1].
    Time and space O(n * m * n * m) with memoisation, instead of enumerating C(n+m, n) splits.
    """
    if n == 0 or m == 0:
        return (1,)
    a, b = u_counts(n - 1, m), u_counts(n, m - 1)
    out = [0] * (n * m + 1)
    for u, c in enumerate(a):
        out[u] += c
    for u, c in enumerate(b):
        out[u + n] += c
    return tuple(out)


def mann_whitney_p_dp(a, b) -> float:
    """Exact two-sided p-value from the U distribution of u_counts (valid when there are no ties)."""
    n, m = len(a), len(b)
    mean = n * m / 2
    observed = abs(mann_whitney_u(a, b) - mean)
    counts = u_counts(n, m)
    extreme = sum(c for u, c in enumerate(counts) if abs(u - mean) >= observed - 1e-12)
    return extreme / comb(n + m, n)


def mann_whitney_p(a, b) -> float:
    """Exact two-sided p-value of the Mann-Whitney U test.

    Under H0 (both samples come from the same distribution) every assignment of the pooled values to two
    groups of sizes n and m is equally likely; p = share of assignments whose U is at least as far from its
    mean n*m/2 as the observed U. A rank test: no normality assumption, valid for tiny samples.
    Without ties the U distribution comes from the dynamic programme u_counts, O(n^2 m^2); with ties every
    split is enumerated (brute force, O(C(n+m, n) * n * m): 252 splits for 5 + 5, 184 756 for 10 + 10).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.concatenate([a, b])
    if len(np.unique(pooled)) == len(pooled):
        return mann_whitney_p_dp(a, b)
    return _mann_whitney_p_enumerate(a, b)


def _mann_whitney_p_enumerate(a, b) -> float:
    """Brute force: share of all splits of the pooled sample whose U is at least as extreme as observed."""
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


def sign_test_p(better: int, worse: int) -> float:
    """Exact two-sided sign test for paired results (ties left out): under "no difference" every pair is
    better or worse with probability 1/2, so the number of better pairs is Binomial(n, 1/2), n = better + worse.

    p = P(|X - n/2| >= |better - n/2|), summed exactly with integers: time O(n), no approximation.
    """
    n = better + worse
    if n == 0:
        return 1.0
    k = min(better, worse)
    tail = sum(comb(n, i) for i in range(k + 1))              # P(X <= k) * 2^n
    return min(1.0, 2 * tail / 2 ** n)


def _sign_test_p_enumerate(better: int, worse: int) -> float:
    """Reference for the tests: enumerate all 2^n sign patterns (small n only)."""
    n = better + worse
    extreme = abs(better - n / 2)
    hits = sum(1 for signs in itertools.product((0, 1), repeat=n) if abs(sum(signs) - n / 2) >= extreme - 1e-12)
    return hits / 2 ** n
