"""Trust-region model management: use a cheap surrogate only where it can be trusted.

Why
---
Decision 12 showed that a surrogate built around one solution (the rollout tracks) is accurate *at* that
solution but not *around* it: an unconstrained search on it moves to regions where it is wrong. The classic
answer from surrogate-based optimisation (Alexandrov et al. 1998, "trust-region model management") is to

    1. build the surrogate m_x around the current point x                       (expensive, once per round)
    2. minimise m_x only inside a box of radius r around x                       (cheap, many evaluations)
    3. evaluate the proposal y with the true objective f                         (expensive, once per round)
    4. compare the actual gain f(x) - f(y) with the predicted gain m_x(x) - m_x(y):
           rho = actual / predicted
       accept y if it is really better; enlarge r if the model was reliable (rho >= 0.75),
       shrink r if the proposal was rejected.

Only accepted steps change x, so the result is never worse than the start (same guarantee as the (1+1)-ES),
and every accepted step is verified with the true objective.

The search inside the box is done in normalised coordinates u with z = x + scale * u, |u_i| <= r, so a
single radius fits genes of very different magnitude.

Time per round: O(cost(make_model) + inner_evals * cost(m) + cost(f)); space O(n) plus the model.
"""

from __future__ import annotations

import time

import numpy as np

import optimizers


def trust_region(true_f, make_model, x0, lower, upper, scale, rng, radius=0.1, rounds=None, seconds=None,
                 inner_evals=100, min_radius=1e-3, max_radius=1.0, meter=None, log=None):
    """Minimise true_f with the help of local surrogates make_model(x) -> (z -> float).

    Returns (best x, best f, history), history = list of dicts, one per round.
    """
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    scale = np.broadcast_to(np.asarray(scale, float), np.shape(x0))
    x = np.clip(np.asarray(x0, float), lower, upper)
    fx = true_f(x)
    if meter is not None:
        meter.count(); meter.record(fx)
    history = []
    end = time.time() + seconds if seconds is not None else float("inf")
    r = 0
    while (rounds is None or r < rounds) and time.time() < end and radius >= min_radius:
        model = make_model(x)
        m = lambda u: model(x + scale * u)
        lo = np.maximum(-radius, (lower - x) / scale)
        hi = np.minimum(radius, (upper - x) / scale)
        u, mu, _ = optimizers.one_plus_one_es(m, np.zeros_like(x), lo, hi, radius / 3, rng,
                                              evaluations=inner_evals)
        y = np.clip(x + scale * u, lower, upper)
        m0 = m(np.zeros_like(x))
        predicted = m0 - mu
        fy = true_f(y) if predicted > 0 else fx
        if meter is not None and predicted > 0:
            meter.count()
        actual = fx - fy
        rho = actual / predicted if predicted > 0 else 0.0
        accepted = predicted > 0 and fy < fx
        history.append(dict(round=r, radius=radius, model_start=m0, model_end=mu, f_old=fx, f_new=fy,
                            rho=rho, accepted=accepted))
        if log is not None:
            log(f"round {r:3d}  r={radius:.4f}  model {m0:.4f}->{mu:.4f}  true {fx:.4f}->{fy:.4f}"
                f"  rho={rho:+.2f}  {'ACCEPT' if accepted else 'reject'}")
        if accepted:
            x, fx = y, fy
            if meter is not None:
                meter.record(fx)
            if rho >= 0.75:
                radius = min(2 * radius, max_radius)
        else:
            radius /= 2
        r += 1
    return x, fx, history
