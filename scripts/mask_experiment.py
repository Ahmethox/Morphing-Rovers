"""Design masks with velocity k-means and compare the surrogate cost with the official fitness."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np
import controller, esa_problem, masks
from evaluate import Evaluator

if __name__ == "__main__":
    udp = esa_problem.load_udp("morphing-rovers")
    t = time.time(); P = masks.sample_patches(udp, step=4.0)
    print(f"patches: {P.shape}  ({time.time()-t:.1f}s)  value range {P.min():.1f}..{P.max():.1f}")
    ones = np.ones((4, 11, 11))
    print(f"all-ones masks   surrogate={masks.surrogate_cost(ones, P):.4f}")
    t = time.time(); forms, cost = masks.best_of_restarts(P, restarts=10)
    print(f"velocity k-means surrogate={cost:.4f}  ({time.time()-t:.1f}s)")
    np.save("results/kmeans_forms.npy", forms)
    with Evaluator() as ev:
        for name, f in [("all-ones", ones), ("k-means", forms)]:
            s = ev.scores(controller.steering_chromosome(forms=f))
            print(f"{name:10s} official fitness = {np.mean(s):.4f}   worst={max(s):.2f}")
