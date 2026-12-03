"""Train on a subset of scenarios, validate on all 30 (does tuning on few scenarios generalise?).

Runs the multi-fidelity tuning (6 parameters) once on TRAIN_SUBSET (one scenario per map) and reports the
score on the subset and on all 30 scenarios, next to the start point.
usage: python scripts/subset_validation.py <seconds>
"""
import sys, random
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np
import algorithms, esa_problem
from evaluate import Evaluator, ALL_SCENARIOS
from vsi.measure import Meter

if __name__ == "__main__":
    seconds = float(sys.argv[1])
    udp = esa_problem.load_udp("morphing-rovers")
    z = np.load("results/fast_ga_1.npy")
    start = algorithms.controller.steering_chromosome(forms=z[:484].reshape(4, 11, 11), theta=float(z[-1]))
    sub = algorithms.TRAIN_SUBSET
    with Meter() as meter:
        [x] = algorithms.tune_official(udp, seconds, meter, random.Random(0), start_forms=z[:484].reshape(4, 11, 11),
                                       start_theta=float(z[-1]), scenarios=sub)
    np.save("results/subset_tuned.npy", x)
    with Evaluator() as ev:
        rows = [("start (GA on fast simulator)", start), ("tuned on 6 scenarios", x)]
        for name, y in rows:
            print(f"{name:30s} subset {ev(y, sub):.4f}   all 30 {ev(y):.4f}   other 24 "
                  f"{ev(y, [s for s in ALL_SCENARIOS if s not in sub]):.4f}")
    print(f"evaluations: {meter.evaluated}")
