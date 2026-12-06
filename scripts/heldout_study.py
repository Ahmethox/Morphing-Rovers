"""Do the improvements carry over to scenarios we never tuned on? (held-out scenarios, src/heldout.py)

Every stage of the solution is scored on the 30 official scenarios and on new random scenarios of the same six
maps (same simulator, same scoring). Consecutive stages are compared scenario by scenario (paired), which
removes most of the scenario-to-scenario noise.

usage: python scripts/heldout_study.py [per_map=10] [seed=2026] [uniform|official]
       (--plot: only redraw from the csv; 'official': route lengths like the official ones, heldout.py)
Writes results/heldout[_official].csv (one row per stage) and, for uniform lengths, docs/img/heldout.png.
"""
import csv
import sys
import time
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import controller
import evaluate
import heldout
import stats
import trajectories


def stages() -> list[tuple[str, np.ndarray]]:
    """The solution after each step of the progress table (README 4.1), rebuilt or loaded from results/."""
    sub = trajectories.load_submission()
    return [
        ("controller, all-ones forms", controller.steering_chromosome()),
        ("k-means forms", controller.steering_chromosome(forms=np.load("results/kmeans_forms.npy"))),
        ("surrogate-ES forms", controller.steering_chromosome(forms=np.load("results/refined_forms.npy"))),
        ("GA on the fast simulator (+ theta)", controller.shape_chromosome(np.load("results/fast_ga_1.npy"))),
        ("official tuning, 6 parameters", np.load("results/best_tuned.npy")),
        ("official ES, 44 parameters", np.load("results/best_official_es.npy")),
        ("+ terminal guidance", np.load("results/terminal_guidance_best.npy")),
        ("+ second official ES (submitted)", sub),
    ]


def paired(a, b) -> tuple[float, float, int, int]:
    """Mean of b - a, its standard error, and how many scenarios got better / worse from a to b."""
    d = np.asarray(b) - np.asarray(a)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), int((d < -1e-12).sum()), int((d > 1e-12).sum())


def plot(rows, out="docs/img/heldout.png") -> None:
    """Left: mean score of every stage. Right: the change made by every step, official vs held-out (paired)."""
    num = lambda r, k: float(r[k]) if r.get(k, "") != "" else np.nan
    names = [r["stage"] for r in rows]
    off = np.array([num(r, "official") for r in rows]); new = np.array([num(r, "heldout") for r in rows])
    y = np.arange(len(rows))[::-1]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, gridspec_kw={"width_ratios": [1, 1.1]})
    ax.plot(off, y, "o", color="#257de0", ms=8, label="official 30 scenarios (tuned on)")
    ax.plot(new, y, "s", color="#f47230", ms=7, label=f"{rows[0]['n_heldout']} new scenarios (never tuned on)")
    for yi, a, b in zip(y, off, new):
        ax.plot([a, b], [yi, yi], color="#bbbbbb", lw=1, zorder=0)
    ax.set_yticks(y, names)
    ax.set_xlabel("mean score (lower is better)")
    ax.set_title("Score of every stage", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)

    d_off = np.array([num(r, "change_official") for r in rows]); d_new = np.array([num(r, "change_heldout") for r in rows])
    se = np.array([num(r, "change_heldout_se") for r in rows])
    h = 0.36
    bx.barh(y[1:] + h / 2, d_off[1:], height=h, color="#257de0", label="official 30 scenarios")
    bx.barh(y[1:] - h / 2, d_new[1:], height=h, color="#f47230", xerr=2 * se[1:], capsize=3,
            error_kw={"elinewidth": 1}, label="new scenarios, ± 2 standard errors (paired)")
    bx.axvline(0, color="#555555", lw=1)
    bx.set_xlabel("change of the mean score made by this step (negative = better)")
    bx.set_title("What each step gained", fontsize=11)
    bx.grid(axis="x", alpha=0.3)
    bx.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    if "--plot" in sys.argv:
        with open("results/heldout.csv", encoding="utf-8") as fh:
            plot(list(csv.DictReader(fh)))
        sys.exit()
    per_map = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
    lengths = sys.argv[3] if len(sys.argv) > 3 else "uniform"
    scen = heldout.random_scenarios(per_map, seed, lengths)
    print(f"{len(scen)} held-out scenarios, {lengths} lengths, mean T_min "
          f"{np.mean([np.linalg.norm(b - a) / 11 for _, a, b in scen]):.0f} steps", flush=True)
    t0 = time.time()
    rows, prev = [], None
    with evaluate.Evaluator() as ev:
        for name, x in stages():
            off = ev.scores(x)
            res = heldout.results(ev, x, scen)
            new = [(1 + d) * t for d, t in res]
            row = {"stage": name, "official": round(float(np.mean(off)), 6), "heldout": round(float(np.mean(new)), 6),
                   "heldout_se": round(float(np.std(new, ddof=1) / np.sqrt(len(new))), 6),
                   "heldout_reached": sum(d == 0 for d, _ in res), "n_heldout": len(new)}
            if prev is not None:
                d_off = float(np.mean(off) - np.mean(prev[0]))
                d_new, se_new, better, worse = paired(prev[1], new)
                row.update(change_official=round(d_off, 6), change_heldout=round(d_new, 6),
                           change_heldout_se=round(se_new, 6), heldout_better=better, heldout_worse=worse,
                           sign_test_p=round(stats.sign_test_p(better, worse), 4))
                print(f"{name:34s} official {row['official']:.4f} ({d_off:+.4f})   held-out {row['heldout']:.4f} "
                      f"({d_new:+.4f} +- {se_new:.4f}; {better} better, {worse} worse, sign test p = {stats.sign_test_p(better, worse):.3f})   "
                      f"reached {row['heldout_reached']}/{len(new)}", flush=True)
            else:
                print(f"{name:34s} official {row['official']:.4f}   held-out {row['heldout']:.4f}   "
                      f"reached {row['heldout_reached']}/{len(new)}", flush=True)
            rows.append(row)
            prev = (off, new)
    keys = list(rows[-1])
    suffix = "" if lengths == "uniform" else "_" + lengths
    with open(f"results/heldout{suffix}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print(f"{ev.simulations} scenario simulations in {time.time() - t0:.0f} s")
    if lengths == "uniform":
        plot(rows)
