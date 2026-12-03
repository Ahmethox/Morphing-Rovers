"""How close is the fast 1-D simulator to the official one? And how fast is it?"""
import sys, time, pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np
import controller, esa_problem, fastsim
from evaluate import Evaluator

if __name__ == "__main__":
    udp = esa_problem.load_udp("morphing-rovers")
    t = time.time(); tracks = fastsim.build_tracks(udp); print(f"tracks built in {time.time()-t:.1f}s")
    with open("results/tracks.pkl", "wb") as f: pickle.dump(tracks, f)
    with Evaluator() as ev:
        for name in ["kmeans_forms", "refined_forms"]:
            forms = np.load(f"results/{name}.npy")
            t = time.time(); fast = fastsim.track_scores(forms, tracks); tf = time.time() - t
            real = ev.scores(controller.steering_chromosome(forms=forms))
            corr = np.corrcoef(fast, real)[0, 1]
            print(f"{name}: fast={np.mean(fast):.4f} ({tf*1000:.0f} ms)  official={np.mean(real):.4f}  corr={corr:.3f}")
