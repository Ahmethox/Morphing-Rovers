"""Oracle test: the official rover (forms, morphing, cooldown) but steering along the Dijkstra path.
Turn rate is limited to 45 degrees per step like the real controller. Compares with straight steering."""
import sys, json, importlib
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np, torch
import esa_problem
udp = esa_problem.load_udp("morphing-rovers")
off = importlib.import_module("official.morphing-rovers")
x = np.load("results/best_tuned.npy")
paths = json.load(open("results/dijkstra_bound.json"))

def run(m, s, path=None, lookahead=30.0):
    rover = off.Rover(x)
    start = off.SCENARIO_POSITIONS[m][s][:2].clone(); goal = off.SCENARIO_POSITIONS[m][s][2:4]
    rover.reset(start); d0 = float((goal - start).norm()); tmin = d0 / 11
    pts = None if path is None else np.array(path[1:] + [goal.numpy().tolist()])
    for t in range(500):
        if pts is not None:
            p = rover.position.numpy()
            k = int(np.argmin(np.linalg.norm(pts - p, axis=1)))
            # first path point at least `lookahead` px ahead
            far = [j for j in range(k, len(pts)) if np.linalg.norm(pts[j] - p) >= lookahead]
            tgt = pts[far[0]] if far else pts[-1]
            want = np.arctan2(tgt[1] - p[1], tgt[0] - p[0])
            diff = (want - rover.angle + np.pi) % (2 * np.pi) - np.pi
            rover.angle = float(rover.angle + np.clip(diff, -np.pi / 4, np.pi / 4))
        rv, mv = udp.env.extract_local_view(rover.position, rover.angle, m)
        a = rover.angle
        rover.update_rover_state(rv, mv, goal - rover.position, d0)
        if pts is not None: rover.angle = a          # keep our heading, ignore the network's turn
        dist = float((goal - rover.position).norm())
        if dist <= 6: return t / tmin
    return (1 + dist / d0) * 500 / tmin

for item in paths:
    m = item["map"]
    print(f"map{m+1}: straight controller={run(m,0):.3f}  follow dijkstra={run(m,0,item['path']):.3f}", flush=True)
