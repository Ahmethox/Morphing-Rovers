"""Long (1+1)-ES directly on the official objective (all 30 scenarios), 44 parameters.

q = [theta, gain, 4 mask scales, 38 morph read-out weights], all in normalised units so one sigma fits all.
q = 0 reproduces the starting chromosome exactly. The best chromosome is saved after every improvement.

usage: python scripts/official_es.py <start .npy> <seconds> <out .npy> [seed=7] [sigma=1.0]
(a restart from an already tuned chromosome should use a new seed and a smaller sigma)
"""
import sys, time, random
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np
import controller, esa_problem, layout, morphpolicy, optimizers
from evaluate import Evaluator

if __name__ == "__main__":
    x0, seconds, out = np.load(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 7
    sigma0 = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    forms0 = layout.masks(x0).copy()
    theta0 = float(layout.get_block(x0, "b_out")[0] / controller.SWITCH_GAIN)
    gain0 = float(layout.get_block(x0, "w_out")[1, 0])
    w0 = layout.get_block(x0, "w_out")[0, 2:].copy()      # read-out weights of the start (0 for a plain start)
    base = morphpolicy.random_feature_chromosome(x0, seed=1, conv_scale=8.0, smooth=True)

    N = 2 + 4 + 38                      # theta, gain, 4 mask scales, 38 read-out weights

    def build(q):
        assert len(q) == N
        theta = theta0 + 0.05 * q[0]
        gain = gain0 + 0.5 * q[1]
        forms = forms0 * (1 + 0.05 * q[2:6])[:, None, None]
        forms = np.clip(forms, -100, 100); forms[:, 5, 5] = np.maximum(forms[:, 5, 5], 1e-16)
        y = base.copy()
        layout.set_masks(y, forms)
        layout.get_block(y, "w_out")[1, 0] = gain
        params = np.concatenate([w0 + 0.5 * q[6:], [controller.SWITCH_GAIN, controller.SWITCH_GAIN * theta]])
        return morphpolicy.apply(y, params)

    assert abs(Evaluator(workers=1)(build(np.zeros(N)), [(0, 0)]) - Evaluator(workers=1)(x0, [(0, 0)])) < 1e-9
    best = [float("inf")]
    t0 = time.time()
    with Evaluator() as ev:
        def f(q):
            y = build(q)
            val = ev(y)
            if val < best[0]:
                best[0] = val
                np.save(out, y)
                print(f"t={time.time()-t0:6.0f}s  best={val:.4f}", flush=True)
            return val
        q, fq, hist = optimizers.one_plus_one_es(f, np.zeros(N), np.full(N, -20.0), np.full(N, 20.0), sigma0,
                                                 np.random.default_rng(seed), seconds=seconds)
    np.save(out.replace(".npy", "_history.npy"), np.array(hist))
    print(f"done: {len(hist)} evaluations, best {fq:.4f}")
    print("udp.fitness:", esa_problem.load_udp("morphing-rovers").fitness(np.load(out))[0])
