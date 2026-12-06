"""Terminal guidance for the map 5/5 near miss: aim beside the sample when close to it (controller.add_terminal_offset).

The sample of map 5/5 lies 1.6 px outside the allowed area; the submitted rover crosses the border 2 px from
it (see scripts/rover_animation.py 5 5). Arriving on a curve along the border instead of straight across it
could collect it.

usage: python scripts/terminal_guidance.py           coarse grid, two stages like scripts/screen_scenario.py:
                                                     1. every (radius, offset) on map 5/5 only (cheap, parallel),
                                                     2. the candidates that collect that sample on all 30
       python scripts/terminal_guidance.py --fine    finer grid around the best coarse point, all 30 scenarios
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
    x = controller.add_terminal_offset(trajectories.load_submission(), 0.0, 0.0)   # the submission without the rule
    grid = [(r, o) for r in (FINE_RADII if fine else RADII) for o in (FINE_OFFSETS if fine else OFFSETS)]
    t0 = time.time()
    best = (np.inf, None, None)
    rows = []
    with evaluate.Evaluator() as ev:
        base = ev.scores(x)
        base_fitness = float(np.mean(base))
        print(f"submission without the rule: map 5/5 {base[24]:.3f}, fitness {base_fitness:.6f}")
        stage1 = [None] * len(grid)
        if not fine:                                          # stage 1: only the target scenario
            stage1 = ev._map(evaluate._job, [(controller.add_terminal_offset(x, r, o), *TARGET) for r, o in grid])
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


if __name__ == "__main__":
    run(fine="--fine" in sys.argv)
