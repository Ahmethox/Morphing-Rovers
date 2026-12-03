"""Dijkstra lower bound vs straight line (free morphing) on one scenario per map."""
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np
import esa_problem, layout, pathplan
from evaluate import scenario_positions

if __name__ == "__main__":
    udp = esa_problem.load_udp("morphing-rovers")
    forms = layout.masks(np.load("results/best_tuned.npy")).copy()
    out = []
    for m in range(6):
        start, goal = scenario_positions(m, 0)
        t = time.time()
        best, straight, path = pathplan.corridor_bound(udp, forms, m, start, goal, stride=8, half_width=100)
        tmin = np.linalg.norm(goal - start) / 11
        print(f"map{m+1}: straight={straight/tmin:.3f} Tmin  dijkstra={best/tmin:.3f} Tmin  "
              f"gain={100*(1-best/straight):.1f}%  ({time.time()-t:.0f}s)", flush=True)
        out.append({"map": m, "straight": straight / tmin, "dijkstra": best / tmin, "path": path})
    json.dump(out, open("results/dijkstra_bound.json", "w"))
