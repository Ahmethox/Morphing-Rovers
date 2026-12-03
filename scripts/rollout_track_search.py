"""(1+1)-ES on the 4 forms + theta using the high-fidelity rollout tracks, validated officially at checkpoints.

usage: python scripts/rollout_track_search.py <evaluations> <checkpoint every> <seed>
"""
import sys, time, pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np
import controller, fastsim, layout, optimizers
from evaluate import Evaluator

if __name__ == "__main__":
    evals, every, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    tracks = pickle.load(open("results/rollout_tracks_q.pkl", "rb"))
    x0 = np.load("results/best_tuned.npy")
    forms0 = layout.masks(x0).copy()
    theta0 = float(layout.get_block(x0, "b_out")[0] / controller.SWITCH_GAIN)
    gain0 = float(layout.get_block(x0, "w_out")[1, 0])
    z0 = np.append(forms0.reshape(-1), theta0)
    lower, upper = np.full(485, -100.0), np.full(485, 100.0)
    lower[layout.MASK_CENTRES] = 1e-16
    lower[-1], upper[-1] = 0.0, 1.0
    f = lambda z: fastsim.cost(z[:484].reshape(4, 11, 11), tracks, z[-1])
    build = lambda z: controller.steering_chromosome(forms=z[:484].reshape(4, 11, 11), gain=gain0, theta=float(z[-1]))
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
