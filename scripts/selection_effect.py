"""How lucky is 2.139? The selection effect of a long search on a rough objective (Decision 17, last part).

The sensitivity lines showed that the submission is a narrow pit and that nearby points score clearly
worse (2.15-2.19). If the neighbourhood behaves like independent random draws f ~ N(mu, sigma), a search that
evaluates n points and keeps the best is expected to end at the *minimum of n draws*:
    E[min of n] = mu + sigma * E[min of n standard normal draws]        (order statistics)
The second factor is estimated here by Monte Carlo (no statistics library). We sample N random points around
the submission, all six officially tuned parameters perturbed at once,
    theta + U(-0.01, 0.01), gain + U(-0.04, 0.04), every mask scale x U(0.98, 1.02),
score them officially (30 scenarios), estimate mu and sigma, and compare E[min of n] with the submitted
score for n = the official evaluations of Decisions 5 and 10 (~300 + ~290 + 162).
Result (N = 300, ~23 minutes): the normal model fits (best of the 300 samples 2.153, predicted 2.152, so the
tail is not heavier than normal), and E[min of 750] is ~2.150, clearly above 2.139 (4.4 standard deviations
below the mean): luck among independent draws does not explain the submission, the search followed structure.
Time O(N * S * T * c) for the samples; the Monte Carlo is O(R * n).
Writes results/selection_effect.csv and docs/img/selection_effect.png.

usage: python scripts/selection_effect.py [N = 300] [seed = 0] [chromosome .npy = results/best_official_es.npy]
"""
import sys, csv, time
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import controller
from evaluate import Evaluator
from sensitivity import with_theta, with_gain, with_scale


def expected_min_standard_normal(n, rng, repeats=20000):
    """Monte Carlo estimate of E[min of n independent N(0, 1) draws]."""
    return float(np.mean([rng.standard_normal(n).min() for _ in range(repeats)]))


def perturb(x, rng):
    """Random point around x: theta, gain and the four mask scales perturbed together."""
    y = with_theta(x, controller.read_theta(x) + rng.uniform(-0.01, 0.01))
    y = with_gain(y, controller.read_gain(x) + rng.uniform(-0.04, 0.04))
    for i in range(4):
        y = with_scale(y, i, rng.uniform(0.98, 1.02))
    return y


if __name__ == "__main__":
    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    x = np.load(sys.argv[3] if len(sys.argv) > 3 else "results/best_official_es.npy")
    t0 = time.time()
    with Evaluator() as ev:
        f0 = ev(x)
        F = np.array([ev(perturb(x, rng)) for _ in range(n_samples)])
    with open("results/selection_effect.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["sample", "official_fitness"]); w.writerows(enumerate(F))
    mu, sigma = F.mean(), F.std(ddof=1)
    print(f"{n_samples} random nearby points: mean {mu:.4f}, std {sigma:.4f}, min {F.min():.4f}, "
          f"max {F.max():.4f}; at or below the submission ({f0:.4f}): {np.sum(F <= f0 + 1e-12)}")
    print(f"submission is {(mu - f0) / sigma:.2f} standard deviations below the mean")
    mc = np.random.default_rng(1)
    expected = {}
    for n in (10, 30, 100, 300, 750):
        expected[n] = mu + sigma * expected_min_standard_normal(n, mc)
        print(f"expected best of {n:4d} draws: {expected[n]:.4f}")
    # check of the normal model on our own sample: is its lower tail heavier than normal?
    print(f"check: best of our {n_samples} samples {F.min():.4f}, normal model predicts "
          f"{mu + sigma * expected_min_standard_normal(n_samples, mc):.4f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(F, bins=15, color="#3b6fb6", edgecolor="white", label=f"{n_samples} random nearby points")
    ax.axvline(f0, color="#d62728", lw=1.5, label=f"submitted {f0:.4f}")
    ax.axvline(expected[750], color="#333333", ls="--", lw=1, label=f"expected best of 750 draws {expected[750]:.4f}")
    ax.set_xlabel("official fitness (30 scenarios)"); ax.set_ylabel("number of points")
    ax.set_title("Random points around the submission vs the submission itself")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.12, 1.0)); ax.grid(True, axis="y", alpha=0.3); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig("docs/img/selection_effect.png", dpi=120)
    print(f"{time.time() - t0:.0f}s")
