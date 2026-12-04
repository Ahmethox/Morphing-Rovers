"""Decision 7: how much could a perfect morph timing gain? Threshold policy vs exact DP vs no cooldown.

For the forms of a chromosome, on the straight-segment tracks (results/tracks.pkl):
    threshold   fastsim.run_track with the chromosome's theta (what our rover does)
    optimal     fastsim.optimal_schedule_steps: fewest steps of any morph policy that knows the terrain ahead
    no cooldown the best form at every pixel, morphing for free (k = 1 track of the per-pixel maximum)
Scores use the official formula (1 + d/d0) * T / T_min. If even the DP needs more than 500 steps, d is taken
from the no-cooldown rover (it gets furthest in 500 steps), so the DP score stays a lower bound.

usage: python scripts/dp_bound.py [chromosome .npy = results/best_tuned.npy]
"""
import sys, time, pickle
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import controller, fastsim
from masks import velocity_matrix

if __name__ == "__main__":
    x = np.load(sys.argv[1] if len(sys.argv) > 1 else "results/best_tuned.npy")
    forms, theta = controller.shape_forms(controller.shape_vector(x)), controller.read_theta(x)
    tracks = pickle.load(open("results/tracks.pkl", "rb"))
    t = time.time()
    rows, unreached = [], 0
    for tr in tracks:
        v = velocity_matrix(forms, tr.patches)
        t_min = tr.length / fastsim.MAX_V
        steps = fastsim.optimal_schedule_steps(v, tr.length)
        free = fastsim.run_track(v.max(axis=0)[None], tr.length, 1.0)
        dp = steps / t_min if steps <= fastsim.MAX_TIME else max(free, fastsim.MAX_TIME / t_min)
        rows.append((fastsim.run_track(v, tr.length, theta), dp, free))
        unreached += steps > fastsim.MAX_TIME
    r = np.mean(rows, axis=0)
    print(f"threshold policy {r[0]:.3f}   optimal morph timing (DP) {r[1]:.3f}   no cooldown {r[2]:.3f}"
          f"   ({time.time() - t:.1f} s, {len(tracks)} tracks, {unreached} too long even for the DP)")
