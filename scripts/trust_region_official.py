"""Trust-region model management (src/trustregion.py) on the masks + morph threshold (Decision 13).

Every round: rebuild the rollout tracks around the current chromosome (one official rollout per scenario),
minimise the fast simulator on them inside a box of relative radius r, verify the proposal on all 30
scenarios with the official simulator, accept only real improvements, adapt r.

usage: python scripts/trust_region_official.py <start .npy> <seconds> <out .npy> [seed=0] [radius=0.05]
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import json
import numpy as np
import controller, fastsim, layout, trustregion
from evaluate import Evaluator

if __name__ == "__main__":
    x0, seconds, out = np.load(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    radius = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
    gain0 = float(layout.get_block(x0, "w_out")[1, 0])
    theta0 = float(layout.get_block(x0, "b_out")[0] / controller.SWITCH_GAIN)
    z0 = np.append(layout.masks(x0).reshape(-1), theta0)

    lower, upper = np.full(485, -100.0), np.full(485, 100.0)
    lower[layout.MASK_CENTRES] = 1e-16
    lower[-1], upper[-1] = 0.0, 1.0
    scale = np.abs(z0) + 0.1                 # relative steps for the mask genes
    scale[-1] = 0.2                          # theta lives in [0, 1]

    def build(z):
        return controller.steering_chromosome(forms=z[:484].reshape(4, 11, 11), gain=gain0, theta=float(z[-1]))

    t0 = time.time()
    with Evaluator() as ev:
        best = [float("inf")]

        def true_f(z):
            y = build(z)
            v = ev(y)
            if v < best[0]:
                best[0] = v
                np.save(out, y)
            return v

        def make_model(z):
            tracks = ev.rollout_tracks(build(z))
            return lambda w: fastsim.cost(w[:484].reshape(4, 11, 11), tracks, float(w[-1]))

        log = lambda s: print(f"t={time.time() - t0:6.0f}s  {s}", flush=True)
        z, fz, hist = trustregion.trust_region(true_f, make_model, z0, lower, upper, scale,
                                               np.random.default_rng(seed), radius=radius, seconds=seconds,
                                               inner_evals=80, min_radius=0.002, max_radius=0.5, log=log)
    Path(out).with_suffix(".json").write_text(json.dumps(hist, indent=1, default=float))
    print(f"done: {len(hist)} rounds, {sum(h['accepted'] for h in hist)} accepted, best {fz:.4f}")
