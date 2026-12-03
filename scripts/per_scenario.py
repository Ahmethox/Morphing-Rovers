"""Per-scenario results of a chromosome (official simulator) as a Markdown table.

usage: python scripts/per_scenario.py <chromosome .npy>
"""
import sys, importlib
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np
import esa_problem

if __name__ == "__main__":
    udp = esa_problem.load_udp("morphing-rovers")
    off = importlib.import_module("official.morphing-rovers")
    rover = off.Rover(np.load(sys.argv[1]))
    print("| map | scenario | T_min (steps) | reached | T / T_min | d / d0 | score |")
    print("|---|---|---|---|---|---|---|")
    total = []
    for m in range(6):
        for s in range(5):
            start, goal = off.SCENARIO_POSITIONS[m][s][:2], off.SCENARIO_POSITIONS[m][s][2:4]
            tmin = float((goal - start).norm()) / off.MAX_VELOCITY
            d, t = udp.run_single_scenario(rover, m, s)
            d, t = float(d), float(t)
            total.append((1 + d) * t)
            print(f"| {m+1} | {s+1} | {tmin:.0f} | {'yes' if d == 0 else 'no'} | {t:.3f} | {d:.3f} | {(1+d)*t:.3f} |")
    print(f"\nmean score (= official fitness): {np.mean(total):.4f}")
