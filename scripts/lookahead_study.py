"""How much does seeing the terrain ahead help the morph decision? (Decision 14)

For look-ahead windows W (pixels of path), the rover morphs to the form with the best mean speed over the
next W pixels (fastsim.run_track_lookahead); theta is re-optimised for every W on a grid. W = 0 is our
current policy, the DP of Decision 7 is the limit of a perfect planner. The network's 89x89 view reaches
~44 px ahead, so windows beyond that cannot be implemented by the official controller.

Second part: the rules a linear read-out of terrain features could implement do not know the current form,
only e_prev. We test the whole family  "morph iff mean speed of the *best* form over the next W px
- lam * e_prev > b"  with the true speeds (an upper bound for any learned version of it).
Writes results/lookahead.csv and docs/img/lookahead.png.

usage: python scripts/lookahead_study.py [chromosome .npy = results/best_tuned.npy]
"""
import sys, csv, pickle
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import controller, fastsim
from masks import velocity_matrix

WINDOWS = [0, 4, 8, 12, 16, 24, 32, 44, 64, 96]


def run_best_ahead_rule(v, length, window, lam, b):
    """Morph iff mean speed of the best form over the next `window` px - lam * e_prev > b (official rules
    otherwise, as in fastsim.run_track)."""
    k, n = v.shape
    best, vb = v.argmax(axis=0), v.max(axis=0)
    c = np.concatenate([[0.0], np.cumsum(vb)])
    i = np.arange(n); hi = np.minimum(i + window + 1, n)
    ahead = (c[hi] - c[i]) / (hi - i)
    pos, mode, cooldown, e_prev = 0.0, 0, 0, 0.0
    t_min = length / fastsim.MAX_V
    for step in range(fastsim.MAX_TIME):
        p = min(int(round(pos)), n - 1)
        vel = v[mode, p]
        if cooldown == 0 and ahead[p] - lam * e_prev > b:
            if best[p] != mode:
                cooldown = fastsim.COOLDOWN + 1
            mode = best[p]
        if cooldown > 0:
            cooldown -= 1
        e_prev = vel
        pos += fastsim.MAX_V * vel
        if length - pos <= fastsim.RADIUS:
            return step / t_min
    return (1 + max(length - pos, 0.0) / length) * fastsim.MAX_TIME / t_min
THETAS = np.round(np.arange(0.1, 1.001, 0.05), 2)

if __name__ == "__main__":
    x = np.load(sys.argv[1] if len(sys.argv) > 1 else "results/best_tuned.npy")
    forms = controller.shape_forms(controller.shape_vector(x))
    tracks = pickle.load(open("results/tracks.pkl", "rb"))
    V = [(velocity_matrix(forms, tr.patches), tr.length) for tr in tracks]
    dp = np.mean([min(fastsim.optimal_schedule_steps(v, L), fastsim.MAX_TIME) / (L / fastsim.MAX_V)
                  for v, L in V])
    rows = []
    for w in WINDOWS:
        scores = [np.mean([fastsim.run_track_lookahead(v, L, th, w) for v, L in V]) for th in THETAS]
        i = int(np.argmin(scores))
        rows.append((w, THETAS[i], scores[i]))
        print(f"window {w:3d} px: best theta {THETAS[i]:.2f}  fast score {scores[i]:.4f}", flush=True)
    print(f"DP (perfect timing): {dp:.4f}")
    print("rules that only see the best form's speed ahead (no knowledge of the current form):")
    for w in [0, 16, 32, 44]:
        res = min((np.mean([run_best_ahead_rule(v, L, w, lam, b) for v, L in V]), lam, b)
                  for lam in [0, 0.5, 1, 1.5, 2] for b in np.round(np.arange(-1, 1.01, 0.05), 2))
        print(f"window {w:3d} px: best score {res[0]:.4f} (lam {res[1]}, b {res[2]})", flush=True)
    with open("results/lookahead.csv", "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["window_px", "theta", "fast_score"]); wr.writerows(rows)

    r = np.array(rows)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(r[:, 0], r[:, 2], "o-", label="threshold policy + look-ahead (best theta)")
    ax.axhline(dp, color="k", ls="--", label=f"DP, perfect timing ({dp:.3f})")
    ax.axvline(44, color="gray", ls=":", label="edge of the network's view (44 px)")
    ax.set_xlabel("look-ahead window (pixels of path)"); ax.set_ylabel("fast-simulator score (30 tracks)")
    ax.set_title("Value of seeing the terrain ahead for the morph decision")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig("docs/img/lookahead.png", dpi=120)
