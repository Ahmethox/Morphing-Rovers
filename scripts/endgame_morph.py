"""End-game morphing: is a form change near the end of the route still worth its cooldown? (controller.add_endgame_threshold)

Close to the sample (d/d0 < r) the morph threshold drops from theta to theta - delta. Every (r, delta) of a grid
is scored on the 30 official scenarios *and* on the 60 held-out scenarios of src/heldout.py, both compared
scenario by scenario with the submission, so a rule is only kept if it helps on scenarios it was not chosen on.

usage: python scripts/endgame_morph.py           first grid (mostly delta > 0: morph less near the end)
       python scripts/endgame_morph.py --more    second grid, delta < 0: morph more near the end
Writes results/endgame_morph[_more].csv.
"""
import csv
import sys
import time
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import controller
import evaluate
import heldout
import trajectories

RADII = [0.03, 0.06, 0.1, 0.2]          # relative distance d/d0 below which the threshold changes
DELTAS = [-0.1, 0.05, 0.1, 0.2, 0.4]    # threshold drop (0.4 > theta: no form change at all near the end)
MORE_RADII = [0.1, 0.2, 0.3, 0.5]
MORE_DELTAS = [-0.1, -0.2, -0.3, -0.65]  # -0.65: theta - delta > 1, i.e. morph whenever the cooldown allows


def paired(a, b) -> tuple[float, float]:
    """Mean of b - a and its standard error."""
    d = np.asarray(b) - np.asarray(a)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


if __name__ == "__main__":
    more = "--more" in sys.argv
    radii, deltas = (MORE_RADII, MORE_DELTAS) if more else (RADII, DELTAS)
    x = trajectories.load_submission()
    scen = heldout.random_scenarios(10, 2026)
    t0 = time.time()
    rows = []
    with evaluate.Evaluator() as ev:
        base_off = ev.scores(x)
        base_new = [(1 + d) * t for d, t in heldout.results(ev, x, scen)]
        print(f"submission: official {np.mean(base_off):.6f}, held-out {np.mean(base_new):.4f}", flush=True)
        for r in radii:
            for delta in deltas:
                y = controller.add_endgame_threshold(x, r, delta)
                off = ev.scores(y)
                new = [(1 + d) * t for d, t in heldout.results(ev, y, scen)]
                d_off, se_off = paired(base_off, off)
                d_new, se_new = paired(base_new, new)
                rows.append({"radius": r, "delta": delta, "official": round(float(np.mean(off)), 6),
                             "change_official": round(d_off, 6), "change_official_se": round(se_off, 6),
                             "change_heldout": round(d_new, 6), "change_heldout_se": round(se_new, 6)})
                print(f"r={r:<5} delta={delta:+.2f}: official {np.mean(off):.6f} ({d_off:+.4f} +- {se_off:.4f})   "
                      f"held-out {d_new:+.4f} +- {se_new:.4f}", flush=True)
    with open(f"results/endgame_morph{'_more' if more else ''}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{ev.simulations} simulations in {time.time() - t0:.0f} s")
