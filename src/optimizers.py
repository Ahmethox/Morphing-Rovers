"""Generic black-box minimisers, written from scratch (no optimisation libraries).

All of them minimise  f(x) -> float  over a real vector x with box bounds [lower, upper], respect a time
budget and an evaluation budget, call meter.count() once per evaluated candidate, and return
(best_x, best_f, history) where history[i] = best value after i+1 evaluations.

    random_search        sample uniformly in a box around x0                     (baseline)
    one_plus_one_es      (1+1)-ES with the 1/5 success rule                      (local search)
    genetic_algorithm    steady generations, tournament selection, uniform
                         crossover, Gaussian mutation, elitism                    (population search)
"""

from __future__ import annotations

import time

import numpy as np


class _Budget:
    """Stop condition shared by all optimisers: a wall-clock limit and/or a number of evaluations."""

    def __init__(self, seconds, evaluations):
        self.end = time.time() + seconds if seconds is not None else float("inf")
        self.left = evaluations if evaluations is not None else float("inf")

    def ok(self) -> bool:
        """True while both time and evaluations are left."""
        return self.left > 0 and time.time() < self.end

    def use(self):
        """Count one evaluation."""
        self.left -= 1


def _tracked(f, meter, budget, history, best):
    """Wrap f so every call counts once and updates the best-so-far history."""
    def g(x):
        budget.use()
        if meter is not None:
            meter.count()
        value = float(f(x))
        if value < best[1]:
            best[0], best[1] = x.copy(), value
            if meter is not None:
                meter.record(value)          # convergence chart: best value over time
        history.append(best[1])
        return value
    return g


def random_search(f, x0, lower, upper, radius, rng, seconds=None, evaluations=None, meter=None):
    """Uniform samples in the box x0 +- radius (clipped to the bounds).

    Time O(E * (n + cost(f))), space O(n). Needs no structure at all: the baseline every method must beat.
    """
    history, best = [], [np.asarray(x0, float).copy(), float("inf")]
    budget = _Budget(seconds, evaluations)
    g = _tracked(f, meter, budget, history, best)
    g(best[0])
    while budget.ok():
        x = np.clip(x0 + rng.uniform(-radius, radius, len(x0)), lower, upper)
        g(x)
    return best[0], best[1], history


def one_plus_one_es(f, x0, lower, upper, sigma, rng, seconds=None, evaluations=None, meter=None,
                    mask=None, restart_below=None):
    """(1+1) Evolution Strategy with Rechenberg's 1/5 success rule.

    child = parent + sigma * N(0, I) on the genes selected by `mask`; the child replaces the parent when it
    is not worse. sigma *= 1.5^(1/4) on success and 1.5^(-1/16) on failure, which keeps the success rate
    near 1/5. Time O(E * (n + cost(f))), space O(n).

    restart_below: in a local minimum every child fails and sigma shrinks geometrically (x 0.975 per failure),
    so the search stalls. If set, sigma is reset to its initial value once it falls below
    restart_below * sigma0; the search continues from the best point (a "step-size restart"; unlike a full
    restart it keeps the progress made so far).
    """
    history, best = [], [np.asarray(x0, float).copy(), float("inf")]
    budget = _Budget(seconds, evaluations)
    g = _tracked(f, meter, budget, history, best)
    parent = best[0].copy()
    parent_f = g(parent)
    genes = np.arange(len(parent)) if mask is None else np.flatnonzero(mask)
    up, down = 1.5 ** 0.25, 1.5 ** (-1 / 16)
    sigma0 = sigma
    while budget.ok():
        if restart_below is not None and sigma < restart_below * sigma0:
            sigma = sigma0
        child = parent.copy()
        child[genes] += sigma * rng.standard_normal(len(genes))
        child = np.clip(child, lower, upper)
        child_f = g(child)
        if child_f <= parent_f:
            parent, parent_f, sigma = child, child_f, sigma * up
        else:
            sigma *= down
    return best[0], best[1], history


def genetic_algorithm(f, x0, lower, upper, sigma, rng, population=16, elite=2, tournament=3,
                      mutation_rate=0.1, seconds=None, evaluations=None, meter=None, mask=None):
    """A real-coded GA.

    population: x0 plus mutated copies of x0.  Each generation:
        keep the `elite` best unchanged;
        fill the rest with children: pick 2 parents by tournament, uniform crossover,
        Gaussian mutation (each selected gene mutated with probability mutation_rate).
    Time O(G * P * (n + cost(f))) for G generations of P individuals, space O(P * n).
    """
    history, best = [], [np.asarray(x0, float).copy(), float("inf")]
    budget = _Budget(seconds, evaluations)
    g = _tracked(f, meter, budget, history, best)
    n = len(x0)
    genes = np.ones(n, bool) if mask is None else np.asarray(mask, bool)

    def mutate(x):
        hit = genes & (rng.random(n) < mutation_rate)
        y = x.copy()
        y[hit] += sigma * rng.standard_normal(hit.sum())
        return np.clip(y, lower, upper)

    pop = [best[0].copy()] + [mutate(best[0]) for _ in range(population - 1)]
    fit = []
    for x in pop:
        if not budget.ok():
            break
        fit.append(g(x))
    pop = pop[:len(fit)]
    while budget.ok():
        order = np.argsort(fit)
        new_pop = [pop[i] for i in order[:elite]]
        new_fit = [fit[i] for i in order[:elite]]

        def pick():
            idx = rng.choice(len(pop), size=min(tournament, len(pop)), replace=False)
            return pop[min(idx, key=lambda i: fit[i])]

        while len(new_pop) < population and budget.ok():
            a, b = pick(), pick()
            child = np.where(rng.random(n) < 0.5, a, b)
            child = mutate(child)
            new_pop.append(child)
            new_fit.append(g(child))
        pop, fit = new_pop, new_fit
    return best[0], best[1], history
