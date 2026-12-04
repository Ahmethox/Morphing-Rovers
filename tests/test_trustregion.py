"""Trust-region model management on a toy problem whose surrogate is only correct near the current point."""

import numpy as np

import optimizers
import trustregion


def true_f(z):
    return float(np.sum((z - 3.0) ** 2))


def make_model(x):
    # exact at x, but far too optimistic away from it (like the rollout tracks of Decision 12):
    # the model error grows with the distance to the point where the model was built
    def m(z):
        d = z - x
        return true_f(z) - 3.0 * float(np.sum(d ** 2)) + 0.5 * float(np.sum(np.abs(d)))
    return m


def test_unconstrained_search_on_the_model_is_misled():
    x0 = np.zeros(5)
    lower, upper = np.full(5, -10.0), np.full(5, 10.0)
    z, _, _ = optimizers.one_plus_one_es(make_model(x0), x0, lower, upper, 1.0, np.random.default_rng(0),
                                         evaluations=500)
    assert true_f(z) > true_f(x0)                    # the model's optimum is a bad point


def test_trust_region_converges_with_the_same_model():
    x0 = np.zeros(5)
    lower, upper = np.full(5, -10.0), np.full(5, 10.0)
    x, fx, hist = trustregion.trust_region(true_f, make_model, x0, lower, upper, 1.0,
                                           np.random.default_rng(0), radius=4.0, rounds=60, inner_evals=60,
                                           min_radius=1e-4, max_radius=4.0)
    assert fx == true_f(x)
    assert fx < 0.05 * true_f(x0)
    # never worse: accepted steps always lower the true objective
    vals = [h["f_old"] for h in hist] + [fx]
    assert all(b <= a for a, b in zip(vals, vals[1:]))
    # the first, too large radius is rejected and shrunk
    assert not hist[0]["accepted"] and hist[1]["radius"] == hist[0]["radius"] / 2


def test_respects_bounds_and_scale():
    lower, upper = np.full(3, -1.0), np.full(3, 2.0)          # optimum 3 lies outside: best is the bound
    x, fx, _ = trustregion.trust_region(true_f, lambda x: true_f, np.zeros(3), lower, upper,
                                        np.array([1.0, 0.1, 10.0]), np.random.default_rng(1), radius=0.5,
                                        rounds=40, inner_evals=40)
    assert np.all(x >= lower) and np.all(x <= upper)
    assert np.allclose(x, 2.0, atol=0.05)
