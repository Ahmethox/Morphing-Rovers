"""Rotation-symmetric (radial) forms: would they make a look-ahead morph policy possible? (Decision 16)

Decision 14 found that the speed of our forms depends on the heading, which the network's unrotated view
cannot see. A radial mask (its value depends only on the distance from the centre) has the same speed in
every direction. Here we measure what that symmetry costs and what it would buy:
    1. symmetrise the tuned forms (radial average)             -> cost of the symmetry as is
    2. optimise radial forms directly: 4 x 20 radii + theta = 81 genes, (1+1)-ES on the fast simulator
    3. for the best radial forms: threshold policy, look-ahead rule (+-8/16/32 px), DP bound
usage: python scripts/radial_forms.py [evaluations=2000] [seeds=2]
"""
import sys, pickle
from concurrent.futures import ProcessPoolExecutor
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import controller, fastsim, optimizers
from lookahead_information import window_means, run_rule

I, J = np.mgrid[-5:6, -5:6]
R2 = I ** 2 + J ** 2
RADII = np.unique(R2)                                    # 20 different distances from the centre
RINGS = np.array([R2 == r for r in RADII], dtype=float)  # (20, 11, 11) indicator of every ring


def expand(q):
    """(4 * 20) ring values -> 4 radial masks (4, 11, 11)."""
    return np.einsum("kr,rij->kij", np.asarray(q).reshape(4, len(RADII)), RINGS)


def ring_means(forms):
    """Radial average of every mask: (4, 20)."""
    return np.array([[f[R2 == r].mean() for r in RADII] for f in forms])


def optimise(args):
    evals, seed = args
    tracks = pickle.load(open("results/tracks.pkl", "rb"))
    x = np.load("results/best_tuned.npy")
    z0 = np.append(ring_means(controller.shape_forms(controller.shape_vector(x))).reshape(-1),
                   controller.read_theta(x))
    lower, upper = np.full(len(z0), -100.0), np.full(len(z0), 100.0)
    lower[[k * len(RADII) for k in range(4)]] = 1e-16         # ring 0 = mask centre, must stay > 0
    lower[-1], upper[-1] = 0.0, 1.0
    f = lambda z: fastsim.cost(expand(z[:-1]), tracks, z[-1])
    z, fz, hist = optimizers.one_plus_one_es(f, z0, lower, upper, 0.5, np.random.default_rng(seed),
                                             evaluations=evals)
    return seed, hist[0], fz, z


if __name__ == "__main__":
    evals = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    tracks = pickle.load(open("results/tracks.pkl", "rb"))
    x = np.load("results/best_tuned.npy")
    forms = controller.shape_forms(controller.shape_vector(x))
    thetas = np.arange(0.0, 1.0, 0.05)
    best_threshold = lambda F: min(fastsim.cost(F, tracks, t) for t in thetas)
    print(f"tuned asymmetric forms      : {best_threshold(forms):.4f}")
    print(f"same forms, radial average  : {best_threshold(expand(ring_means(forms))):.4f}")

    with ProcessPoolExecutor(min(seeds, 7)) as pool:
        runs = list(pool.map(optimise, [(evals, s) for s in range(seeds)]))
    for s, start, end, z in runs:
        print(f"radial ES seed {s}: {start:.4f} -> {end:.4f} (theta {z[-1]:.2f})")
    z = min(runs, key=lambda r: r[2])[3]
    F = expand(z[:-1])
    V = [(tr.velocities(F), tr.length) for tr in tracks]
    share = np.bincount(np.concatenate([v.argmax(axis=0) for v, _ in V]), minlength=4)
    share = share / share.sum()
    dp = np.mean([min(fastsim.optimal_schedule_steps(v, L), fastsim.MAX_TIME) / (L / fastsim.MAX_V)
                  for v, L in V])
    print(f"best radial forms: threshold {min(np.mean([fastsim.run_track(v, L, t) for v, L in V]) for t in thetas):.4f}"
          f", DP bound {dp:.4f}, share of pixels where each form is best {np.round(share, 3)}")
    for h in (8, 16, 32):
        W = [window_means(v, h) for v, _ in V]
        r = min(np.mean([run_rule(v, L, w, t) for (v, L), w in zip(V, W)]) for t in np.arange(0.1, 0.9, 0.05))
        print(f"  look-ahead rule +-{h} px: {r:.4f}")
