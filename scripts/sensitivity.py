"""One-dimensional sensitivity of the official fitness around the submitted solution (Decisions 13 and 17).

The ablation showed that moving theta by 0.007 already costs 0.009. Here we look at the whole curve: the
official fitness (all 30 scenarios) along a line through the submitted chromosome, one parameter at a time,
everything else fixed:
    theta    morph threshold, tuned value +- 0.05 (the GA on the fast simulator gave 0.35)
    gain     steering gain, tuned value x 0.8 .. 1.2
A smooth bowl would mean a local model could find the minimum; a jagged curve is the roughness of
Decision 13 seen directly. Every point is one official evaluation, so K points per line cost O(K * S * T * c).
Writes results/sensitivity.csv and docs/img/sensitivity.png.
With --fine: only the gain, tuned value +- 0.08 in steps of 0.01 (between the neighbours of the coarse line),
to measure the width of the pit; writes results/sensitivity_fine.csv, no figure.

usage: python scripts/sensitivity.py [points per line = 21] [chromosome .npy = results/best_official_es.npy]
       python scripts/sensitivity.py --fine [chromosome .npy]
"""
import sys, csv, time
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import controller, layout
from evaluate import Evaluator


def with_theta(x, theta):
    """Copy of x with morph threshold theta (b_out[0] = SWITCH_GAIN * theta)."""
    y = np.array(x, dtype=float)
    layout.get_block(y, "b_out")[0] = controller.SWITCH_GAIN * theta
    return y


def with_gain(x, gain):
    """Copy of x with steering gain `gain` (weight of the angle wire into out[1])."""
    y = np.array(x, dtype=float)
    layout.get_block(y, "w_out")[1, controller.WIRE] = gain
    return y


if __name__ == "__main__":
    fine = "--fine" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--fine"]
    if fine:
        args = ["17"] + args
    k = int(args[0]) if len(args) > 0 else 21
    x = np.load(args[1] if len(args) > 1 else "results/best_official_es.npy")
    theta0, gain0 = controller.read_theta(x), controller.read_gain(x)
    if fine:
        lines = {"gain": (np.linspace(gain0 - 0.08, gain0 + 0.08, k), with_gain, gain0)}
    else:
        lines = {"theta": (np.linspace(theta0 - 0.05, theta0 + 0.05, k), with_theta, theta0),
                 "gain": (np.linspace(0.8 * gain0, 1.2 * gain0, k), with_gain, gain0)}
    rows, t0 = [], time.time()
    with Evaluator() as ev:
        for name, (values, build, _) in lines.items():
            for v in values:
                rows.append((name, float(v), ev(build(x, v))))
                print(f"{name} {v:.4f}: {rows[-1][2]:.4f}", flush=True)
    with open("results/sensitivity_fine.csv" if fine else "results/sensitivity.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["parameter", "value", "official_fitness"]); w.writerows(rows)
    if fine:
        f = np.array([r[2] for r in rows])
        print(f"best {f.min():.6f} at gain {rows[int(f.argmin())][1]:.4f}; points within 0.005 of it: "
              f"{np.sum(f < f.min() + 0.005)} of {len(f)}")
        sys.exit(0)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, (name, (values, _, centre)) in zip(ax, lines.items()):
        f = np.array([r[2] for r in rows if r[0] == name])
        a.plot(values, f, "o-", ms=3)
        a.axvline(centre, color="gray", ls="--", lw=1, label="submitted")
        steps = np.abs(np.diff(f))
        a.set_title(f"{name}: median |step| {np.median(steps):.4f}, max {steps.max():.4f}")
        a.set_xlabel(name); a.set_ylabel("official fitness (30 scenarios)")
        a.grid(True, alpha=0.3); a.legend(fontsize=8)
    fig.suptitle("Official fitness along one parameter, all others as submitted")
    fig.tight_layout(); fig.savefig("docs/img/sensitivity.png", dpi=120)
    print(f"{time.time() - t0:.0f}s")
