"""Refine the k-means masks with a (1+1)-ES on the surrogate cost, then check with the official fitness."""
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
    P = masks.sample_patches(udp, step=4.0)
    forms = np.load("results/kmeans_forms.npy")
    t = time.time()
    refined, hist = masks.refine_es(forms, P, iterations=int(sys.argv[1]) if len(sys.argv) > 1 else 1500)
    print(f"surrogate {hist[0]:.4f} -> {hist[-1]:.4f} in {time.time()-t:.1f}s")
    np.save("results/refined_forms.npy", refined)
    with Evaluator() as ev:
        s = ev.scores(controller.steering_chromosome(forms=refined))
        print(f"refined official fitness = {np.mean(s):.4f}  worst={max(s):.2f}")
