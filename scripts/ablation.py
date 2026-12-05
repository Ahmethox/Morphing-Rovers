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
Writes results/ablation.csv, results/ablation_scenarios.csv (every variant on every scenario),
docs/img/ablation.png and docs/img/ablation_scenarios.png (per-scenario change: where each component matters).

usage: python scripts/ablation.py [chromosome .npy = results/best_official_es.npy]
       python scripts/ablation.py --plot      (only redraw the figure from results/ablation.csv)
"""
import sys, csv, time
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import controller, layout, morphpolicy
from evaluate import Evaluator, ALL_SCENARIOS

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

def plot(rows):
    """Horizontal bars: fitness change of every variant against the submitted solution, largest at the top."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = dict(rows)["full solution"]
    items = sorted(((n, f - base) for n, f in rows if n != "full solution"), key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh([n for n, _ in items], [d for _, d in items], height=0.55, color="#3b6fb6")
    for i, (_, d) in enumerate(items):
        ax.text(d + 0.006, i, f"+{d:.3f}", va="center", fontsize=8, color="#333333")
    ax.set_xlim(0, max(d for _, d in items) * 1.15)
    ax.set_xlabel(f"official fitness change vs submitted ({base:.4f}); lower is better")
    ax.set_title("Ablation: one component switched off at a time")
    ax.grid(True, axis="x", alpha=0.3); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(); fig.savefig("docs/img/ablation.png", dpi=120)


def plot_scenarios(names, S):
    """Heat map of the per-scenario change S[v] - S[full] (diverging: blue = better, red = worse, white = 0)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    D = S[1:] - S[0]
    lim = np.abs(D).max()
    fig, ax = plt.subplots(figsize=(11, 3.8))
    im = ax.imshow(D, cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -lim, lim), aspect="auto")
    ax.set_yticks(range(len(names) - 1)); ax.set_yticklabels(names[1:], fontsize=8)
    ax.set_xticks(range(len(ALL_SCENARIOS)))
    ax.set_xticklabels([f"{m + 1}/{s + 1}" for m, s in ALL_SCENARIOS], rotation=90, fontsize=7)
    for b in range(5, len(ALL_SCENARIOS), 5):
        ax.axvline(b - 0.5, color="#666666", lw=0.6)
    ax.set_xlabel("map / scenario")
    ax.set_title("Per-scenario change of the official score when one component is switched off")
    fig.colorbar(im, ax=ax, label="score change (red = worse)")
    fig.tight_layout(); fig.savefig("docs/img/ablation_scenarios.png", dpi=120)


if __name__ == "__main__" and "--plot" in sys.argv:
    with open("results/ablation.csv") as fh:
        plot([(r["variant"], float(r["official_fitness"])) for r in csv.DictReader(fh)])
    S = np.loadtxt("results/ablation_scenarios.csv", delimiter=",", skiprows=1, usecols=range(1, 31))
    plot_scenarios(NAMES, S)
elif __name__ == "__main__":
    x = np.load(sys.argv[1] if len(sys.argv) > 1 else "results/best_official_es.npy")
    print(f"theta {controller.read_theta(x):.3f}, gain {controller.read_gain(x):.3f}, "
          f"read-out |w|_1 {np.abs(layout.get_block(x, 'w_out')[0, FREE]).sum():.2f}")
    rows, S = [], []
    t0 = time.time()
    with Evaluator() as ev:
        for name in NAMES:
            S.append(ev.scores(variant(x, name)))           # 30 scenario scores; the fitness is their mean
            rows.append((name, float(np.mean(S[-1]))))
            d = np.array(S[-1]) - S[0]
            print(f"{name:24s} {rows[-1][1]:.4f}  ({rows[-1][1] - rows[0][1]:+.4f})  "
                  f"worse in {np.sum(d > 1e-9):2d}, better in {np.sum(d < -1e-9):2d} of 30 scenarios", flush=True)
    S = np.array(S)
    with open("results/ablation.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["variant", "official_fitness"]); w.writerows(rows)
    with open("results/ablation_scenarios.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["variant"] + [f"map{m + 1}_s{s + 1}" for m, s in ALL_SCENARIOS])
        w.writerows([name] + list(r) for name, r in zip(NAMES, S))
    plot(rows)
    plot_scenarios(NAMES, S)
    print(f"{time.time() - t0:.0f}s")
