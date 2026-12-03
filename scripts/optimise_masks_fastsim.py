"""Optimise the 4 masks + the morph threshold theta on the fast 1-D simulator, then validate officially.

usage: python scripts/optimise_masks_fastsim.py <method: es|ga|rs> <evaluations> <seed>
"""
import sys, time, pickle, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np
import controller, esa_problem, fastsim, optimizers
from evaluate import Evaluator

if __name__ == "__main__":
    method, evals, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    tracks = pickle.load(open("results/tracks.pkl", "rb"))
    forms0 = np.load("results/refined_forms.npy")
    z0 = np.append(forms0.reshape(-1), 0.35)                  # genes: 484 mask values + theta
    lower = np.full(485, -100.0); upper = np.full(485, 100.0)
    lower[[60 + 121 * i for i in range(4)]] = 1e-16          # mask centres
    lower[-1], upper[-1] = 0.0, 1.0                           # theta in [0, 1]
    f = lambda z: fastsim.cost(z[:484].reshape(4, 11, 11), tracks, z[-1])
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
        s = ev.scores(controller.steering_chromosome(forms=z[:484].reshape(4, 11, 11), theta=float(z[-1])))
        print(f"official fitness (threshold controller) = {np.mean(s):.4f}")
