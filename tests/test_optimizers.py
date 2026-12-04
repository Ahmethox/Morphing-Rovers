"""The generic optimisers on functions whose minimum we know."""

import numpy as np
import pytest

import optimizers
from vsi.measure import Meter


def sphere(x):
    return float(np.sum((x - 3.0) ** 2))


@pytest.mark.parametrize("method", ["random_search", "one_plus_one_es", "genetic_algorithm"])
def test_never_worse_than_start_and_respects_bounds(method):
    rng = np.random.default_rng(0)
    x0 = np.zeros(10)
    lower, upper = np.full(10, -1.0), np.full(10, 5.0)
    algo = getattr(optimizers, method)
    with Meter() as meter:
        x, fx, hist = algo(sphere, x0, lower, upper, 1.0, rng, evaluations=300, meter=meter)
    assert fx <= sphere(x0) and fx == pytest.approx(sphere(x))
    assert np.all(lower <= x) and np.all(x <= upper)
    assert all(b <= a for a, b in zip(hist, hist[1:]))          # best-so-far never increases
    assert len(hist) == meter.evaluated == 300


def test_es_and_ga_beat_random_search_on_the_sphere():
    lower, upper = np.full(20, -10.0), np.full(20, 10.0)
    res = {}
    for method in ["random_search", "one_plus_one_es", "genetic_algorithm"]:
        rng = np.random.default_rng(1)
        res[method] = getattr(optimizers, method)(sphere, np.zeros(20), lower, upper, 1.0, rng,
                                                  evaluations=2000)[1]
    assert res["one_plus_one_es"] < 0.01                         # converges to the optimum (3, ..., 3)
    assert res["one_plus_one_es"] < res["random_search"]
    assert res["genetic_algorithm"] < res["random_search"]


def test_mask_restricts_which_genes_move():
    rng = np.random.default_rng(2)
    mask = np.zeros(6, bool); mask[:2] = True
    x, _, _ = optimizers.one_plus_one_es(sphere, np.zeros(6), np.full(6, -9.0), np.full(6, 9.0), 1.0, rng,
                                         evaluations=200, mask=mask)
    assert np.all(x[2:] == 0) and np.any(x[:2] != 0)


def rastrigin(x):
    return float(np.sum(x ** 2) + 10 * np.sum(1 - np.cos(2 * np.pi * x)))


def test_step_size_restarts_escape_local_minima():
    # from x0 = 3 the plain ES gets stuck in the local minimum next to the start (every child fails, sigma
    # shrinks to nothing); resetting sigma lets it jump to better basins
    lower, upper = np.full(5, -5.12), np.full(5, 5.12)

    def run(restart_below, seed):
        return optimizers.one_plus_one_es(rastrigin, np.full(5, 3.0), lower, upper, 1.0,
                                          np.random.default_rng(seed), evaluations=3000,
                                          restart_below=restart_below)[1]

    plain = [run(None, s) for s in range(10)]
    restarted = [run(0.05, s) for s in range(10)]
    assert np.mean(restarted) < np.mean(plain)
    assert all(r <= rastrigin(np.full(5, 3.0)) for r in restarted)       # never worse than the start
