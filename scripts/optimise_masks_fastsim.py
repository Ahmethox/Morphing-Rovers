"""Optimise the 4 masks + the morph threshold theta on the fast 1-D simulator, then validate officially.

usage: python scripts/optimise_masks_fastsim.py <method: es|ga|rs> <evaluations> <seed>
"""
import sys, time, pickle, json
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import controller, esa_problem, fastsim, optimizers
from evaluate import Evaluator

if __name__ == "__main__":
    method, evals, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    tracks = pickle.load(open("results/tracks.pkl", "rb"))
    forms0 = np.load("results/refined_forms.npy")
    z0 = np.append(forms0.reshape(-1), 0.35)                  # genes: 484 mask values + theta
    lower, upper = controller.shape_bounds()                  # mask bounds, theta in [0, 1]
    f = lambda z: fastsim.cost(controller.shape_forms(z), tracks, z[-1])
    rng = np.random.default_rng(seed)
    t = time.time()
    if method == "es":
        z, fz, hist = optimizers.one_plus_one_es(f, z0, lower, upper, 0.5, rng, evaluations=evals)
    elif method == "ga":
        z, fz, hist = optimizers.genetic_algorithm(f, z0, lower, upper, 1.0, rng, evaluations=evals)
    else:
        z, fz, hist = optimizers.random_search(f, z0, lower, upper, 1.0, rng, evaluations=evals)
    print(f"{method}: fast cost {hist[0]:.4f} -> {fz:.4f} in {time.time()-t:.0f}s, theta={z[-1]:.3f}")
    np.save(f"results/fast_{method}_{seed}.npy", z)
    np.save(f"results/fast_{method}_{seed}_history.npy", np.array(hist))
    with Evaluator() as ev:
        s = ev.scores(controller.shape_chromosome(z))
        print(f"official fitness (threshold controller) = {np.mean(s):.4f}")
