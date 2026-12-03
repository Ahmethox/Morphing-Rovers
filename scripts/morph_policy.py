"""Optimise the terrain-aware morph read-out on the fast simulator, then validate officially.

usage: python scripts/morph_policy.py <evaluations> <feature seed> [conv_scale] [smooth 0/1]
"""
import sys, time, pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np, torch
import esa_problem, layout, masks, morphpolicy, optimizers
from evaluate import Evaluator

if __name__ == "__main__":
    evals, seed = int(sys.argv[1]), int(sys.argv[2])
    torch.set_num_threads(8)
    udp = esa_problem.load_udp("morphing-rovers")
    x0 = np.load("results/best_tuned.npy")
    conv_scale = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0
    smooth = len(sys.argv) > 4 and sys.argv[4] == '1'
    x = morphpolicy.random_feature_chromosome(x0, seed=seed, conv_scale=conv_scale, smooth=smooth)
    tracks = pickle.load(open("results/tracks.pkl", "rb"))
    t = time.time()
    phis = morphpolicy.feature_tracks(udp, x)
    print(f"feature tracks: {time.time()-t:.0f}s; phi std {np.concatenate(phis).std(0).mean():.3f}", flush=True)
    forms = layout.masks(x0).copy()
    V = [masks.velocity_matrix(forms, tr.patches) for tr in tracks]
    L = [tr.length for tr in tracks]
    theta = float(layout.get_block(x0, "b_out")[0] / 10)
    p0 = np.zeros(40); p0[38] = 10.0; p0[39] = 10.0 * theta        # = the threshold policy
    f = lambda p: morphpolicy.cost(p, V, L, phis)
    lower, upper = np.full(40, -100.0), np.full(40, 100.0)
    t = time.time()
    p, fp, hist = optimizers.one_plus_one_es(f, p0, lower, upper, 1.0, np.random.default_rng(seed), evaluations=evals)
    print(f"fast cost: threshold policy {hist[0]:.4f} -> read-out {fp:.4f} ({time.time()-t:.0f}s)", flush=True)
    y = morphpolicy.apply(x, p)
    np.save(f"results/morph_policy_{seed}_{conv_scale}_{int(smooth)}.npy", y)
    with Evaluator() as ev:
        print(f"official: start {ev(x0):.4f}  random-feature net with threshold read-out {ev(morphpolicy.apply(x, p0)):.4f}  "
              f"optimised read-out {ev(y):.4f}")
