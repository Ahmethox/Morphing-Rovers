"""(1+1)-ES on the 4 forms + theta using the high-fidelity rollout tracks, validated officially at checkpoints.

usage: python scripts/rollout_track_search.py <evaluations> <checkpoint every> <seed>
"""
import sys, time, pickle
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import controller, fastsim, optimizers
from evaluate import Evaluator

if __name__ == "__main__":
    evals, every, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    tracks = pickle.load(open("results/rollout_tracks_q.pkl", "rb"))
    x0 = np.load("results/best_tuned.npy")
    gain0 = controller.read_gain(x0)
    z0 = controller.shape_vector(x0)
    lower, upper = controller.shape_bounds()
    f = lambda z: fastsim.cost(controller.shape_forms(z), tracks, z[-1])
    build = lambda z: controller.shape_chromosome(z, gain0)
    rng = np.random.default_rng(seed)
    z, sigma = z0.copy(), 0.3
    best_official = (None, None)
    with Evaluator() as ev:
        print(f"start: fast {f(z0):.4f}  official {ev(build(z0)):.4f}", flush=True)
        done = 0
        while done < evals:
            t = time.time()
            z, fz, hist = optimizers.one_plus_one_es(f, z, lower, upper, sigma, rng, evaluations=every)
            done += every
            off = ev(build(z))
            print(f"after {done:5d} fast evals: fast {fz:.4f}  official {off:.4f}  ({time.time()-t:.0f}s)", flush=True)
            if best_official[0] is None or off < best_official[0]:
                best_official = (off, z.copy())
                np.save("results/rollout_search_best.npy", build(z))
    print(f"best official: {best_official[0]:.4f}")
