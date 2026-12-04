"""Optimisers for the ESA Morphing Rovers challenge, registered for `python tasks.py run`.

Every optimiser has the signature  algo(udp, budget_seconds, meter, rng) -> [chromosome]
(run.py then scores the chromosome with the official udp.fitness on all 30 scenarios).

    official_example the example chromosome of the challenge                          (reference)
    random_search    uniform random chromosomes inside the official bounds            (baseline)
    hand_designed    steering controller + all-ones masks, no search                  (Decision 1)
    velocity_kmeans  + masks from velocity k-means and (1+1)-ES on the surrogate      (Decision 3)
    es_fastsim       + masks and morph threshold by (1+1)-ES on the fast simulator    (Decision 4)
    ga_fastsim       + masks and morph threshold by a GA on the fast simulator        (Decision 4)
    multi_fidelity   ga_fastsim, then (1+1)-ES on 6 parameters with the official simulator (Decision 5)

Expensive pre-computations (terrain patches, tracks) are cached in results/ so that repeated runs
only pay for the search itself.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

import controller
import fastsim
import layout
import masks
import optimizers
from evaluate import ALL_SCENARIOS, Evaluator

CACHE = Path("results")
# One scenario per map: a cheap, diverse training subset for searches that use the official simulator.
TRAIN_SUBSET = [(m, 0) for m in range(6)]


def _cached(name: str, build):
    path = CACHE / name
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)
    value = build()
    path.parent.mkdir(exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(value, f)
    return value


def patches(udp) -> np.ndarray:
    """Terrain patches every 4 px along the 30 straight paths (input of velocity k-means), cached."""
    return _cached("patches.pkl", lambda: masks.sample_patches(udp, step=4.0))


def tracks(udp) -> list:
    """Straight-segment tracks of the fast simulator for the 30 scenarios, cached."""
    return _cached("tracks.pkl", lambda: fastsim.build_tracks(udp))


def _np_rng(rng) -> np.random.Generator:
    return np.random.default_rng(rng.randrange(2 ** 32))


# ---------------------------------------------------------------------------------------------------------
def random_search(udp, budget_seconds, meter, rng):
    """Baseline: uniform random chromosomes in the official bounds, scored on TRAIN_SUBSET.

    Time O(E * S * T * c) for E samples, space O(n). Expected to be terrible: in 19 133 dimensions a random
    network almost never steers to the target.
    """
    lower, upper = map(np.array, udp.get_bounds())
    g = _np_rng(rng)
    start = layout.INDEX["hyper"][0]

    def sample():
        x = g.uniform(lower, upper)
        x[start:] = np.round(x[start:])
        return x

    best, best_f = None, float("inf")
    with Evaluator() as ev:
        import time
        end = time.time() + budget_seconds
        while best is None or time.time() < end:
            x = sample()
            meter.count()
            f = ev(x, TRAIN_SUBSET)
            if f < best_f:
                best, best_f = x, f
                meter.record(f)
    return [best]


def official_example(udp, budget_seconds, meter, rng):
    """The example chromosome shipped with the challenge (reference point, official fitness 7.985)."""
    meter.count()
    return [np.asarray(udp.example(), dtype=float)]


def hand_designed(udp, budget_seconds, meter, rng):
    """Decision 1: the straight-to-target controller with all-ones masks. One evaluation, no search."""
    meter.count()
    return [controller.steering_chromosome()]


def _kmeans_forms(udp, budget_seconds, meter, rng):
    P = patches(udp)
    forms, _ = masks.best_of_restarts(P, restarts=10, meter=meter)
    iterations = max(50, int(budget_seconds * 40))          # ~40 surrogate evaluations per second
    forms, hist = masks.refine_es(forms, P, iterations=iterations, seed=rng.randrange(2 ** 31), meter=meter)
    meter.record(hist[-1])
    return forms


def velocity_kmeans(udp, budget_seconds, meter, rng):
    """Decision 3: masks from velocity k-means + (1+1)-ES on the surrogate travel time; greedy morphing."""
    return [controller.steering_chromosome(forms=_kmeans_forms(udp, budget_seconds / 2, meter, rng))]


def _fastsim_search(method, udp, budget_seconds, meter, rng):
    """Decision 4: optimise 484 mask genes + theta on the fast 1-D simulator, starting from k-means forms."""
    T = tracks(udp)
    forms0 = _kmeans_forms(udp, min(10.0, budget_seconds / 4), meter, rng)
    z0 = np.append(forms0.reshape(-1), 0.35)
    lower, upper = controller.shape_bounds()
    f = lambda z: fastsim.cost(controller.shape_forms(z), T, z[-1])
    g = _np_rng(rng)
    seconds = budget_seconds * 0.75
    if method == "es":
        z, _, _ = optimizers.one_plus_one_es(f, z0, lower, upper, 0.5, g, seconds=seconds, meter=meter)
    else:
        z, _, _ = optimizers.genetic_algorithm(f, z0, lower, upper, 1.0, g, seconds=seconds, meter=meter)
    return [controller.shape_chromosome(z)]


def es_fastsim(udp, budget_seconds, meter, rng):
    """Decision 4 with the (1+1)-ES as search method."""
    return _fastsim_search("es", udp, budget_seconds, meter, rng)


def ga_fastsim(udp, budget_seconds, meter, rng):
    """Decision 4 with the genetic algorithm as search method."""
    return _fastsim_search("ga", udp, budget_seconds, meter, rng)


def tune_official(udp, budget_seconds, meter, rng, start_forms=None, start_theta=0.35,
                  scenarios=ALL_SCENARIOS):
    """Decision 5: multi-fidelity. Coarse search on the fast simulator, fine tuning on the official one.

    Only 6 numbers are tuned with the exact objective: p = [theta, gain, s_0, s_1, s_2, s_3], where s_i
    scales mask i (the velocity function compares the *norm* of form and terrain, so the scale matters).
    In 6 dimensions a (1+1)-ES needs only tens of evaluations, which the 9 s official evaluation allows.
    Time O(E * S * T * c), space O(n).
    """
    if start_forms is None:
        z = _fastsim_search("ga", udp, min(60.0, budget_seconds / 3), meter, rng)[0]
        start_forms = layout.masks(z).copy()
        start_theta = controller.read_theta(z)

    def build(p):
        forms = start_forms * p[2:6, None, None]
        forms = np.clip(forms, -100, 100)
        forms[:, 5, 5] = np.maximum(forms[:, 5, 5], 1e-16)
        return controller.steering_chromosome(forms=forms, gain=p[1], theta=p[0])

    p0 = np.array([start_theta, 4.0, 1, 1, 1, 1])
    lower = np.array([0.0, 1.0, 0.5, 0.5, 0.5, 0.5])
    upper = np.array([1.0, 20.0, 2.0, 2.0, 2.0, 2.0])
    with Evaluator() as ev:
        p, _, _ = optimizers.one_plus_one_es(lambda q: ev(build(q), scenarios), p0, lower, upper, 0.05,
                                             _np_rng(rng), seconds=budget_seconds, meter=meter)
    return [build(p)]


ALGORITHMS: dict = {
    "official_example": official_example,
    "random_search": random_search,
    "hand_designed": hand_designed,
    "velocity_kmeans": velocity_kmeans,
    "es_fastsim": es_fastsim,
    "ga_fastsim": ga_fastsim,
    "multi_fidelity": tune_official,
}
