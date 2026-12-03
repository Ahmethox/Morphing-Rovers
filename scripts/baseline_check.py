"""Quick check: official example vs. our straight-to-target controller on all 30 scenarios."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np
import controller, esa_problem
from evaluate import Evaluator, ALL_SCENARIOS

if __name__ == "__main__":
    udp = esa_problem.load_udp("morphing-rovers")
    with Evaluator() as ev:
        for name, x in [("example", udp.example()), ("steering, all-ones masks", controller.steering_chromosome())]:
            t = time.time()
            s = ev.scores(x)
            print(f"{name:28s} mean={np.mean(s):.4f}  time={time.time()-t:.1f}s")
            print("   ", " ".join(f"{v:.2f}" for v in s))
