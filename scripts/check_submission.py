"""Score the submission file with the official ESA fitness function (nothing of ours in the scoring).

usage: python scripts/check_submission.py [submission .json]     (~30 s)
Reads submission/morphing-rovers.json, checks its length and the bounds of every gene, and prints the value
of the official udp.fitness (mean score over the 30 scenarios; 1.0 would be perfect).
"""
import sys
import time
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import esa_problem
from trajectories import load_submission

if __name__ == "__main__":
    file = sys.argv[1] if len(sys.argv) > 1 else "submission/morphing-rovers.json"
    x = load_submission(file)
    udp = esa_problem.load_udp("morphing-rovers")
    low, high = udp.get_bounds()
    print(f"{file}: {len(x)} genes (expected {len(low)}), all inside the bounds: "
          f"{bool(np.all((x >= low) & (x <= high)))}")
    t = time.perf_counter()
    fitness = udp.fitness(x)[0]
    print(f"official udp.fitness = {fitness:.6f}   ({time.perf_counter() - t:.0f} s; 1.0 would be perfect)")
