"""Our Dijkstra must agree with brute force (all simple paths) on small random graphs."""

import itertools
import random

import pytest

from pathplan import dijkstra


def brute_force(n, edges, s, g):
    best = float("inf")
    others = [v for v in range(n) if v not in (s, g)]
    for r in range(len(others) + 1):
        for middle in itertools.permutations(others, r):
            path = (s, *middle, g)
            if all((a, b) in edges for a, b in zip(path, path[1:])):
                best = min(best, sum(edges[(a, b)] for a, b in zip(path, path[1:])))
    return best


@pytest.mark.parametrize("seed", range(20))
def test_dijkstra_equals_brute_force(seed):
    rng = random.Random(seed)
    n = rng.randint(2, 7)
    edges = {(a, b): rng.uniform(0, 10) for a in range(n) for b in range(n) if a != b and rng.random() < 0.4}
    neighbours = lambda u: [(b, c) for (a, b), c in edges.items() if a == u]
    dist, path = dijkstra(n, neighbours, 0, n - 1)
    assert dist == pytest.approx(brute_force(n, edges, 0, n - 1))
    if dist < float("inf"):
        assert path[0] == 0 and path[-1] == n - 1
        assert sum(edges[(a, b)] for a, b in zip(path, path[1:])) == pytest.approx(dist)
