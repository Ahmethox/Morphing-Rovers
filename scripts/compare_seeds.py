"""Statistical comparison of random search, (1+1)-ES (with and without step-size restarts) and GA
on the fast simulator (masks + theta).

Section 4.2 of the README compares one run per method. Stochastic optimisers must be compared over several
seeds: here every method runs R times from the same start (k-means refined forms, theta = 0.35) with the
same evaluation budget, the runs in parallel processes. We report mean ± standard deviation of the final
fast cost, a convergence plot (median and min-max band of the best-so-far curve) and, for every pair of
methods, the exact two-sided Mann-Whitney U test (src/stats.py: rank test, no normality assumption,
computed exactly by dynamic programming over the rank sums, so no statistics library is needed).
Writes results/compare_seeds.csv and docs/img/compare_seeds.png.

usage: python scripts/compare_seeds.py [evaluations=2000] [runs=5]
"""
import sys, csv, pickle, itertools
from functools import partial
from concurrent.futures import ProcessPoolExecutor
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import controller, fastsim, optimizers
from stats import mann_whitney_p

METHODS = {"random search": optimizers.random_search, "(1+1)-ES": optimizers.one_plus_one_es,
           "ES + restarts": partial(optimizers.one_plus_one_es, restart_below=0.05),
           "GA": optimizers.genetic_algorithm}
STEP = {"random search": 1.0, "(1+1)-ES": 0.5, "ES + restarts": 0.5, "GA": 1.0}   # as in optimise_masks_fastsim


def one_run(args):
    method, evals, seed = args
    tracks = pickle.load(open("results/tracks.pkl", "rb"))
    z0 = np.append(np.load("results/refined_forms.npy").reshape(-1), 0.35)
    lower, upper = controller.shape_bounds()
    f = lambda z: fastsim.cost(controller.shape_forms(z), tracks, z[-1])
    _, fz, hist = METHODS[method](f, z0, lower, upper, STEP[method], np.random.default_rng(seed),
                                  evaluations=evals)
    return method, seed, fz, np.array(hist)


if __name__ == "__main__":
    evals = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    jobs = [(m, evals, seed) for m in METHODS for seed in range(runs)]
    with ProcessPoolExecutor(7) as pool:
        results = list(pool.map(one_run, jobs))

    final = {m: np.array([r[2] for r in results if r[0] == m]) for m in METHODS}
    with open("results/compare_seeds.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["method", "seed", "final_fast_cost"])
        w.writerows((m, s, f) for m, s, f, _ in results)
    print(f"{'method':15s} {'mean':>8s} {'std':>8s} {'best':>8s} {'worst':>8s}   ({runs} runs, {evals} evaluations)")
    for m, v in final.items():
        print(f"{m:15s} {v.mean():8.4f} {v.std(ddof=1):8.4f} {v.min():8.4f} {v.max():8.4f}")
    for a, b in itertools.combinations(METHODS, 2):
        print(f"Mann-Whitney {a} vs {b}: p = {mann_whitney_p(final[a], final[b]):.2g}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in METHODS:
        H = np.array([r[3] for r in results if r[0] == m])
        e = np.arange(1, H.shape[1] + 1)
        line, = ax.plot(e, np.median(H, axis=0), label=f"{m} (median of {runs})")
        ax.fill_between(e, H.min(axis=0), H.max(axis=0), color=line.get_color(), alpha=0.2)
    ax.set_xlabel("fast-simulator evaluations"); ax.set_ylabel("best fast cost so far")
    ax.set_title("Convergence over seeds (band = min-max)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig("docs/img/compare_seeds.png", dpi=120)
