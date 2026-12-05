"""Designing the 4 rover forms (masks) from the terrain itself.

Idea
----
The speed factor of a form F on a terrain patch P is the official velocity function V(F, P) in [0, 1]
(it is 1 when F has the same "shape" and the same "size"/norm as P). When the rover is allowed to morph,
it always takes the fastest of its 4 forms, so on patch P it moves with  max_i V(F_i, P).

The time to cross a path of patches P_1..P_n is proportional to  sum_j 1 / max_i V(F_i, P_j).
So a good set of forms minimises the *surrogate cost*

    C(F_0..F_3) = mean_j  1 / max_i V(F_i, P_j)

over the patches the rover will actually stand on. This is a clustering problem: every patch is
"served" by its best form, and every form should look like the patches it serves. We solve it with a
Lloyd / k-means style algorithm in which the distance is replaced by the official velocity function:

    1. initialise 4 forms with k-means++ seeding (spread-out patches)
    2. repeat:  assign every patch to the form with the highest velocity       (assignment step)
                replace every form by the mean of the patches assigned to it   (update step)
    3. stop when the assignment does not change (or after max_iter rounds)

Patches are collected along the straight line from every landing site to its sample, with the rover
facing the sample (the hand-designed controller drives almost exactly this way). Evaluating C costs
O(N * k * 121) numpy operations instead of a full simulation, so we can try many mask sets cheaply.
"""

from __future__ import annotations

import numpy as np
import torch

import layout
import optimizers
from evaluate import ALL_SCENARIOS, scenario_positions

EPS_C = 0.03 ** 2          # same constant as the official velocity function


def prepare_patches(patches: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The part of the velocity function that depends on the terrain only: patch norms (N,) and the unit
    patches as a (121, N) matrix. Computed once per patch set; O(N * 121) time and space."""
    p = patches.reshape(len(patches), -1).astype(float)
    pn = np.linalg.norm(p, axis=1)
    return pn, np.ascontiguousarray((p / pn[:, None]).T)


def velocity_prepared(forms: np.ndarray, pn: np.ndarray, pu_t: np.ndarray) -> np.ndarray:
    """velocity_matrix with the terrain part from prepare_patches: only O(k * N * 121) for the dot products,
    no (N, 121) temporary arrays. This is what the fast simulator calls thousands of times."""
    f = forms.reshape(len(forms), -1).astype(float)
    fn = np.linalg.norm(f, axis=1)[:, None]                 # (k,1)
    pn = pn[None, :]                                        # (1,N)
    luminance = (2 * fn * pn + EPS_C) / (fn ** 2 + pn ** 2 + EPS_C)
    # ||a - b|| for unit vectors = sqrt(2 - 2 a.b)
    dist = np.sqrt(np.maximum(2 - 2 * (f / fn) @ pu_t, 0.0))
    distance = (2 - dist) * 0.5
    metric = (1 - distance * np.sqrt(luminance)) * 2
    return 1.0 / (1 + metric ** 3)


def velocity_matrix(forms: np.ndarray, patches: np.ndarray) -> np.ndarray:
    """V[i, j] = official velocity of form i on patch j, vectorised.  forms (k,11,11), patches (N,11,11).

    Time O(k * N * 121), space O(k * N).
    """
    return velocity_prepared(forms, *prepare_patches(patches))


def surrogate_cost(forms: np.ndarray, patches: np.ndarray) -> float:
    """Mean of 1 / (best velocity) over all patches: proportional to the expected travel time."""
    return float(np.mean(1.0 / velocity_matrix(forms, patches).max(axis=0)))


def sample_patches(udp, scenarios=ALL_SCENARIOS, step: float = 4.0) -> np.ndarray:
    """Terrain under the rover (11x11, rotated to its heading) every `step` pixels on the straight paths.

    Time O(total path length / step) calls of the official extract_local_view.
    """
    out = []
    for m, s in scenarios:
        start, goal = scenario_positions(m, s)
        delta = goal - start
        length = float(np.linalg.norm(delta))
        heading = float(np.arctan2(delta[1], delta[0]))
        for t in np.arange(0.0, length, step):
            pos = torch.Tensor(start + delta * (t / length))
            _, mode_view = udp.env.extract_local_view(pos, heading, m)
            out.append(mode_view.numpy().copy())
    return np.array(out)


def _kmeans_pp_seed(patches: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++: first centre at random, next ones far (in velocity terms) from the chosen ones."""
    centres = [patches[rng.integers(len(patches))]]
    for _ in range(1, k):
        best = velocity_matrix(np.array(centres), patches).max(axis=0)
        weight = (1.0 / best - 1.0) ** 2 + 1e-12                  # slow patches are likely new centres
        centres.append(patches[rng.choice(len(patches), p=weight / weight.sum())])
    return np.array(centres)


def velocity_kmeans(patches: np.ndarray, k: int = 4, max_iter: int = 50, seed: int = 0, meter=None):
    """Lloyd iterations with the velocity function as similarity. Returns (forms, cost history).

    Time O(max_iter * k * N * 121), space O(k * N).

    Unlike classic k-means, the mean-update does not always lower *this* cost (the velocity function is
    not a squared distance), so we keep the best forms seen during the iterations.
    """
    rng = np.random.default_rng(seed)
    forms = _kmeans_pp_seed(patches, k, rng)
    labels = None
    best_forms, best_cost = forms.copy(), surrogate_cost(forms, patches)
    history = [best_cost]
    for _ in range(max_iter):
        if meter is not None:
            meter.count()
        new_labels = velocity_matrix(forms, patches).argmax(axis=0)       # assignment step
        if labels is not None and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for i in range(k):                                                # update step
            members = patches[labels == i]
            if len(members):
                forms[i] = members.mean(axis=0)
        cost = surrogate_cost(forms, patches)
        if cost < best_cost:
            best_forms, best_cost = forms.copy(), cost
        history.append(best_cost)
    return best_forms, history


def refine_es(forms: np.ndarray, patches: np.ndarray, iterations: int = 2000, sigma: float = 1.0,
              seed: int = 0, meter=None):
    """(1+1) Evolution Strategy with the 1/5 success rule on the surrogate cost.

    k-means minimises "distance to the cluster mean", which is close to, but not the same as, the travel
    time 1/max V. This step optimises the travel-time surrogate directly:
        child = parent + sigma * N(0, I);  keep the child if it is not worse;
        sigma grows (x1.5^(1/4)) after a success and shrinks (x1.5^(-1/16)) after a failure,
        so that about 1 in 5 mutations succeeds (Rechenberg's rule).
    The loop itself is optimizers.one_plus_one_es (same random numbers, same results as the hand-written
    loop this function had before); here we only flatten the masks and set the official mask bounds.
    Time O(iterations * k * N * 121), space O(k * N).
    """
    lower = np.full(forms.shape, -layout.MASK_BOUND)
    lower[..., 5, 5] = layout.CENTRE_MIN
    upper = np.full(forms.shape, layout.MASK_BOUND)
    cost = lambda z: surrogate_cost(z.reshape(forms.shape), patches)
    best, _, history = optimizers.one_plus_one_es(cost, forms.reshape(-1), lower.reshape(-1), upper.reshape(-1),
                                                  sigma, np.random.default_rng(seed),
                                                  evaluations=iterations + 1, meter=meter)
    return best.reshape(forms.shape), history


def best_of_restarts(patches: np.ndarray, restarts: int = 10, k: int = 4, meter=None):
    """Run velocity_kmeans from several random seeds and keep the forms with the lowest surrogate cost."""
    best = None
    for seed in range(restarts):
        forms, hist = velocity_kmeans(patches, k=k, seed=seed, meter=meter)
        if best is None or hist[-1] < best[1]:
            best = (forms, hist[-1])
    return best
