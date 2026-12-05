"""Two-dimensional grid of theta x gain around the submitted solution (Decision 17, last part).

The sensitivity lines move one parameter at a time. Because the objective is a field of narrow pits, a
deeper pit might sit at a *combination* the (1+1)-ES never tried. Here every combination of
    theta  = tuned value + {-3, ..., +3} x 0.0025
    gain   = tuned value + {-3, ..., +3} x 0.01
is scored officially (all 30 scenarios), everything else as submitted: 7 x 7 = 49 evaluations, ~12 minutes,
O(K^2 * S * T * c) time for a K x K grid. The best grid point is saved (never the submission itself; any
candidate must still go through scripts/make_submission.py).
Writes results/pit_grid.csv, results/pit_grid_best.npy and docs/img/pit_grid.png.

usage: python scripts/pit_grid.py [K = 7] [chromosome .npy = results/best_official_es.npy]
"""
import sys, csv, time
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import controller
from evaluate import Evaluator
from sensitivity import with_theta, with_gain

if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    x = np.load(sys.argv[2] if len(sys.argv) > 2 else "results/best_official_es.npy")
    theta0, gain0 = controller.read_theta(x), controller.read_gain(x)
    steps = np.arange(k) - k // 2
    thetas, gains = theta0 + 0.0025 * steps, gain0 + 0.01 * steps
    F = np.zeros((k, k))
    t0 = time.time()
    with Evaluator() as ev:
        for i, th in enumerate(thetas):
            for j, g in enumerate(gains):
                F[i, j] = ev(with_gain(with_theta(x, th), g))
            print(f"theta {th:.4f}: " + " ".join(f"{v:.4f}" for v in F[i]), flush=True)
    with open("results/pit_grid.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["theta", "gain", "official_fitness"])
        w.writerows((th, g, F[i, j]) for i, th in enumerate(thetas) for j, g in enumerate(gains))
    i, j = np.unravel_index(F.argmin(), F.shape)
    np.save("results/pit_grid_best.npy", with_gain(with_theta(x, thetas[i]), gains[j]))
    c = k // 2
    print(f"submitted {F[c, c]:.6f}; best {F[i, j]:.6f} at theta {thetas[i]:.4f}, gain {gains[j]:.4f}; "
          f"grid median {np.median(F):.4f}; points within 0.005 of the best: {np.sum(F < F.min() + 0.005)}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 5))
    im = ax.imshow(F, origin="lower", cmap="Blues_r", aspect="auto",
                   extent=[gains[0] - 0.005, gains[-1] + 0.005, thetas[0] - 0.00125, thetas[-1] + 0.00125])
    for a in range(k):
        for b in range(k):
            ax.text(gains[b], thetas[a], f"{F[a, b]:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if F[a, b] < np.median(F) else "#222222")
    ax.plot(gain0, theta0, marker="s", ms=22, mfc="none", mec="#d62728", mew=1.5)
    ax.set_xlabel("steering gain"); ax.set_ylabel("morph threshold θ")
    ax.set_title("Official fitness on a θ × gain grid (square = submitted)")
    fig.colorbar(im, ax=ax, label="official fitness (lower is better)")
    fig.tight_layout(); fig.savefig("docs/img/pit_grid.png", dpi=120)
    print(f"{time.time() - t0:.0f}s")
