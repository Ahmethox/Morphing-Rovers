"""Terminal guidance for the map 5/5 near miss: aim beside the sample when close to it (controller.add_terminal_offset).

The sample of map 5/5 lies 1.6 px outside the allowed area; the submitted rover crosses the border 2 px from
it (see scripts/rover_animation.py 5 5). Arriving on a curve along the border instead of straight across it
could collect it.

usage: python scripts/terminal_guidance.py           coarse grid, two stages like scripts/screen_scenario.py:
                                                     1. every (radius, offset) on map 5/5 only (cheap, parallel),
                                                     2. the candidates that collect that sample on all 30
       python scripts/terminal_guidance.py --fine    finer grid around the best coarse point, all 30 scenarios
       python scripts/terminal_guidance.py --plot    figure docs/img/terminal_guidance.png (needs the coarse csv
                                                     and results/terminal_guidance_best.npy)
Writes results/terminal_guidance[_fine].csv and results/terminal_guidance_best.npy (best candidate, if it beats
the submission).
"""
import csv
import sys
import time
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import controller
import evaluate
import trajectories

RADII = [0.01, 0.015, 0.02, 0.03, 0.04, 0.06]                 # relative distance d/d0 where the offset starts
OFFSETS = [-40, -30, -25, -20, -15, -10, -5, 5, 10, 15, 20, 30]  # degrees beside the sample
FINE_RADII = [0.004, 0.006, 0.008, 0.01, 0.012, 0.015]
FINE_OFFSETS = [-14, -12, -10, -8, -6, -4, -2]
TARGET = (4, 4)                                               # map 5, scenario 5 (0-based)
MISS = 2.4                                                    # a miss on map 5/5 scores >= 2.54


def write_csv(path: str, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def full(ev, c, base, label: str) -> float:
    """Official fitness of candidate c on all 30 scenarios, with how many scenarios changed against base."""
    scores = ev.scores(c)
    f = float(np.mean(scores))
    worse = sum(a > b + 1e-12 for a, b in zip(scores, base))
    better = sum(a < b - 1e-12 for a, b in zip(scores, base))
    print(f"  {label}: map 5/5 {scores[24]:.3f}, fitness {f:.6f} ({better} better, {worse} worse of 30)")
    return f


def run(fine: bool) -> None:
    x = np.load("results/best_official_es.npy")    # the Decision 10 solution (2.1393) the grid was run on
    grid = [(r, o) for r in (FINE_RADII if fine else RADII) for o in (FINE_OFFSETS if fine else OFFSETS)]
    t0 = time.time()
    best = (np.inf, None, None)
    rows = []
    with evaluate.Evaluator() as ev:
        base = ev.scores(x)
        base_fitness = float(np.mean(base))
        print(f"start (Decision 10 solution): map 5/5 {base[24]:.3f}, fitness {base_fitness:.6f}")
        stage1 = [None] * len(grid)
        if not fine:                                          # stage 1: only the target scenario
            stage1 = ev.candidate_scores([controller.add_terminal_offset(x, r, o) for r, o in grid], TARGET)
        for (r, o), s1 in zip(grid, stage1):
            row = {"radius": r, "offset_deg": o, "map5_sc5": "" if s1 is None else round(s1, 4), "fitness": ""}
            if s1 is None or s1 < MISS:
                c = controller.add_terminal_offset(x, r, o)
                row["fitness"] = round(full(ev, c, base, f"r={r:<6} offset={o:+4d}"), 6)
                if row["fitness"] < best[0]:
                    best = (row["fitness"], (r, o), c)
            rows.append(row)
    write_csv(f"results/terminal_guidance{'_fine' if fine else ''}.csv", rows)
    print(f"{sum(row['fitness'] != '' for row in rows)} of {len(rows)} scored on all 30; {time.time() - t0:.0f} s")
    if best[0] < base_fitness:
        np.save("results/terminal_guidance_best.npy", best[2])
        print(f"best: radius {best[1][0]}, offset {best[1][1]} deg -> {best[0]:.6f} "
              f"(submission {base_fitness:.6f}); saved results/terminal_guidance_best.npy")


def read_csv(path: str) -> list:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def plot(out: str = "docs/img/terminal_guidance.png") -> None:
    """(a) the last steps on map 5/5 without and with the rule, (b) the coarse grid: who collects the sample."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    import importlib
    official = importlib.import_module("official.morphing-rovers")
    udp, _ = evaluate._load()
    border = udp.env.heightmap_sizes[TARGET[0]][1] - official.MIN_BORDER_DISTANCE      # x <= 2748 is allowed
    sub = np.load("results/terminal_guidance_best.npy")              # the chromosome of Decision 19
    runs = [("without the rule (2.1393)", controller.add_terminal_offset(sub, 0.0, 0.0), "#257de0"),
            ("with the rule: r = 0.008, −14° (2.1253)", sub, "#f47230")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})

    goal = None
    for label, x, colour in runs:
        p = trajectories.record(x, *TARGET)
        goal = p.goal
        tail = p.xy[-14:]
        ax.plot(tail[:, 0], tail[:, 1], "-o", color=colour, ms=5, lw=2, label=f"{label}: {p.outcome}")
        ax.plot(*tail[-1], "o", ms=11, mfc="none", mec=colour, mew=2.5)
    ax.axvspan(border, border + 30, color="#888888", alpha=0.25, lw=0)
    ax.axvline(border, color="#555555", lw=1.2)
    ax.text(border + 0.6, goal[1] + 30, "outside the\nallowed area\n(x > 2748)", fontsize=9, color="#333333")
    ax.add_patch(Circle(goal, official.SAMPLE_RADIUS, fill=False, ls="--", lw=1.5, color="black"))
    ax.plot(*goal, "*", ms=14, mfc="white", mec="black")
    ax.set_xlim(goal[0] - 40, goal[0] + 12); ax.set_ylim(goal[1] - 12, goal[1] + 55)
    ax.set_aspect("equal")
    ax.set_xlabel("x (px)"); ax.set_ylabel("y (px)")
    ax.set_title("(a) map 5/5: last 13 steps; dashed circle = sample radius 6 px", fontsize=11)
    ax.legend(loc="lower left", fontsize=9)

    rows = read_csv("results/terminal_guidance.csv")
    radii = sorted({float(r["radius"]) for r in rows})
    offsets = sorted({int(r["offset_deg"]) for r in rows})
    grid = np.full((len(offsets), len(radii)), np.nan)
    for r in rows:
        if r["fitness"]:
            grid[offsets.index(int(r["offset_deg"])), radii.index(float(r["radius"]))] = float(r["fitness"])
    cmap = plt.get_cmap("Blues_r").copy()
    cmap.set_bad("#d9d9d9")                                   # missed: grey, not the scale
    im = bx.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=2.12, vmax=2.35, aspect="auto", origin="lower")
    for i, o in enumerate(offsets):
        for j, rad in enumerate(radii):
            v = grid[i, j]
            bx.text(j, i, "missed" if np.isnan(v) else f"{v:.3f}", ha="center", va="center", fontsize=8,
                    color="#555555" if np.isnan(v) else ("white" if v < 2.2 else "black"))
    bx.set_xticks(range(len(radii)), [f"{r:g}" for r in radii]); bx.set_yticks(range(len(offsets)), offsets)
    bx.set_xlabel("radius r (relative distance d/d0 where the offset starts)")
    bx.set_ylabel("offset (degrees beside the sample)")
    bx.set_title("(b) coarse grid: official fitness when the map 5/5 sample is collected", fontsize=11)
    fig.colorbar(im, ax=bx, label="official fitness (30 scenarios)", shrink=0.85)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    if "--plot" in sys.argv:
        plot()
    else:
        run(fine="--fine" in sys.argv)
