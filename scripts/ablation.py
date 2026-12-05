"""Ablation study of the submitted solution: switch off one component at a time, official fitness (30 scenarios).

Section 4.1 shows the order in which the components were *added*; that order hides interactions (a component
added late can only be judged next to everything before it). Here we start from the final chromosome and
remove or reset one component at a time, everything else unchanged:

    morph read-out off       38 random-feature read-out weights -> 0 (plain threshold rule)
    never morph              out[0] < 0 always: the rover keeps form 0
    morph whenever allowed   out[0] > 0 always: the official rule picks the best form after every cooldown
    theta from the GA        the threshold found on the fast simulator (0.35) instead of the tuned one
    k-means forms            the forms after velocity k-means + surrogate ES, before the fast-simulator and
                             official search (results/refined_forms.npy)
    all-ones forms           all 4 masks = 1: every form is the same, morphing has no effect
    gain x0.5 / x2           steering gain halved / doubled

Every row is one official evaluation (30 scenarios, run in parallel), so the whole table takes ~1-2 minutes.
Writes results/ablation.csv.

usage: python scripts/ablation.py [chromosome .npy = results/best_official_es.npy]
"""
import sys, csv, time
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import controller, layout, morphpolicy
from evaluate import Evaluator

FREE = morphpolicy.FREE


def variant(x, name):
    """Copy of x with one component switched off (see the module docstring)."""
    y = np.array(x, dtype=float)
    w_out, b_out = layout.get_block(y, "w_out"), layout.get_block(y, "b_out")
    if name == "morph read-out off":
        w_out[0, FREE] = 0.0
    elif name == "never morph":
        w_out[0, FREE] = 0.0; b_out[0] = -1e3
    elif name == "morph whenever allowed":
        w_out[0, FREE] = 0.0; b_out[0] = 1e3
    elif name == "theta from the GA":
        b_out[0] = controller.SWITCH_GAIN * 0.35
    elif name == "k-means forms":
        layout.set_masks(y, np.load("results/refined_forms.npy"))
    elif name == "all-ones forms":
        layout.set_masks(y, np.ones_like(layout.masks(y)))
    elif name == "gain x0.5":
        w_out[1, controller.WIRE] *= 0.5
    elif name == "gain x2":
        w_out[1, controller.WIRE] *= 2.0
    elif name != "full solution":
        raise ValueError(name)
    return y


NAMES = ["full solution", "morph read-out off", "never morph", "morph whenever allowed", "theta from the GA",
         "k-means forms", "all-ones forms", "gain x0.5", "gain x2"]

if __name__ == "__main__":
    x = np.load(sys.argv[1] if len(sys.argv) > 1 else "results/best_official_es.npy")
    print(f"theta {controller.read_theta(x):.3f}, gain {controller.read_gain(x):.3f}, "
          f"read-out |w|_1 {np.abs(layout.get_block(x, 'w_out')[0, FREE]).sum():.2f}")
    rows = []
    t0 = time.time()
    with Evaluator() as ev:
        for name in NAMES:
            f = ev(variant(x, name))
            rows.append((name, f))
            print(f"{name:24s} {f:.4f}  ({f - rows[0][1]:+.4f})", flush=True)
    with open("results/ablation.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["variant", "official_fitness"]); w.writerows(rows)
    print(f"{time.time() - t0:.0f}s")
