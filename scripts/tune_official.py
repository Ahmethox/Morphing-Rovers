"""Long multi-fidelity run: tune theta, gain and mask scales on the official simulator.

usage: python scripts/tune_official.py <start .npy from optimise_masks_fastsim.py> <seconds>
"""
import sys, time, random
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np
import algorithms, esa_problem
from vsi.measure import Meter

if __name__ == "__main__":
    z = np.load(sys.argv[1]); seconds = float(sys.argv[2])
    udp = esa_problem.load_udp("morphing-rovers")
    with Meter() as meter:
        x = algorithms.tune_official(udp, seconds, meter, random.Random(0),
                                     start_forms=z[:484].reshape(4, 11, 11), start_theta=float(z[-1]))[0]
    for t, e, v in meter.history:
        print(f"t={t:7.1f}s  eval={e:4d}  best={v:.4f}")
    np.save("results/best_tuned.npy", x)
    print("official udp.fitness:", udp.fitness(x))
