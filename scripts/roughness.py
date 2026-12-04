"""How rough is the objective? Official fitness and fast-simulator model along random directions (Decision 13).

For random unit directions d (same relative scaling as the trust region) we evaluate
    f(x + eps * scale * d)        official fitness, all 30 scenarios
    m(x + eps * scale * d)        fast simulator on rollout tracks recorded at x
for eps from 1e-4 to 3e-2. A smooth function changes by O(eps); a rough one jumps already at tiny eps.
Writes results/roughness.csv and docs/img/roughness.png.

usage: python scripts/roughness.py <chromosome .npy> [directions=3] [tag]
With a tag the outputs are results/roughness_<tag>.csv and docs/img/roughness_<tag>.png.
"""
import sys, csv
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import controller, fastsim
from evaluate import Evaluator

EPS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]

if __name__ == "__main__":
    x0 = np.load(sys.argv[1])
    n_dir = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    tag = f"_{sys.argv[3]}" if len(sys.argv) > 3 else ""
    gain0 = controller.read_gain(x0)
    z0 = controller.shape_vector(x0)
    scale = np.abs(z0) + 0.1
    scale[-1] = 0.2

    lower, upper = controller.shape_bounds()
    build = lambda z: controller.shape_chromosome(np.clip(z, lower, upper), gain0)

    rng = np.random.default_rng(0)
    rows = []
    with Evaluator() as ev:
        tracks = ev.rollout_tracks(build(z0))
        model = lambda z: fastsim.cost(controller.shape_forms(np.clip(z, lower, upper)), tracks,
                                       float(np.clip(z[-1], 0, 1)))
        f0, m0 = ev(build(z0)), model(z0)
        print(f"start: official {f0:.4f}  model {m0:.4f}", flush=True)
        for k in range(n_dir):
            d = rng.standard_normal(controller.SHAPE_GENES)
            d /= np.sqrt(np.mean(d ** 2))                  # unit RMS: eps = typical relative change per gene
            for eps in EPS:
                z = z0 + eps * scale * d
                f, m = ev(build(z)), model(z)
                rows.append((k, eps, f - f0, m - m0))
                print(f"dir {k} eps {eps:.0e}: official {f - f0:+.4f}  model {m - m0:+.4f}", flush=True)
    worse = sum(r[2] > 0 for r in rows)
    print(f"official fitness worse in {worse} of {len(rows)} perturbations")

    with open(f"results/roughness{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["direction", "eps", "delta_official", "delta_model"]); w.writerows(rows)

    r = np.array(rows)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for col, name, mk in [(2, "official fitness", "o"), (3, "fast simulator (rollout tracks)", "s")]:
        ax.loglog(r[:, 1], np.abs(r[:, col]) + 1e-5, mk, alpha=0.6, label=name)
        med = [np.median(np.abs(r[r[:, 1] == e, col])) for e in EPS]
        ax.loglog(EPS, np.array(med) + 1e-5, "-", color=ax.lines[-1].get_color())
    ax.loglog(EPS, [0.5 * e for e in EPS], "k--", label="smooth reference: slope 1")
    ax.set_xlabel("relative perturbation eps"); ax.set_ylabel("|change of the score|")
    ax.set_title("Roughness of the objective around the tuned solution")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout(); fig.savefig(f"docs/img/roughness{tag}.png", dpi=120)
