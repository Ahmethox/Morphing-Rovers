"""Dijkstra paths (free-morphing model) for all 30 scenarios, in parallel -> results/plans.json."""
import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
from concurrent.futures import ProcessPoolExecutor
import numpy as np

def plan(args):
    m, s = args
    import torch; torch.set_num_threads(1)
    import esa_problem, layout, pathplan
    from evaluate import scenario_positions
    udp = esa_problem.load_udp("morphing-rovers")
    forms = layout.masks(np.load("results/best_tuned.npy")).copy()
    start, goal = scenario_positions(m, s)
    best, straight, path = pathplan.corridor_bound(udp, forms, m, start, goal, stride=8, half_width=100)
    tmin = np.linalg.norm(goal - start) / 11
    return {"map": m, "scenario": s, "straight": straight / tmin, "dijkstra": best / tmin,
            "path": [list(map(float, p)) for p in path]}

if __name__ == "__main__":
    t = time.time()
    jobs = [(m, s) for m in range(6) for s in range(5)]
    with ProcessPoolExecutor(7) as pool:
        plans = list(pool.map(plan, jobs))
    json.dump(plans, open("results/plans.json", "w"))
    st = np.mean([p["straight"] for p in plans]); dj = np.mean([p["dijkstra"] for p in plans])
    print(f"30 plans in {time.time()-t:.0f}s: straight {st:.3f}  dijkstra {dj:.3f}  gain {100*(1-dj/st):.1f}%")
