"""Fidelity of fast-simulator tracks built from official rollouts vs straight segments."""
import time, pickle
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import controller, esa_problem, fastsim, layout
from evaluate import Evaluator, ALL_SCENARIOS

def build(sc):
    import torch; torch.set_num_threads(1)
    udp = esa_problem.load_udp("morphing-rovers")
    return fastsim.build_tracks_from_rollouts(udp, np.load("results/best_tuned.npy"), [sc])[0]

if __name__ == "__main__":
    t = time.time()
    with ProcessPoolExecutor(7) as pool:
        tracks = list(pool.map(build, ALL_SCENARIOS))
    with open("results/rollout_tracks_q.pkl", "wb") as fh:
        pickle.dump(tracks, fh)
    print(f"rollout tracks built in {time.time()-t:.0f}s", flush=True)
    straight = fastsim.load_tracks("results/tracks.pkl")
    x = np.load("results/best_tuned.npy"); F = layout.masks(x).copy(); th = controller.read_theta(x)
    with Evaluator() as ev:
        real = ev.scores(x)
    for name, T in [("straight", straight), ("rollout", tracks)]:
        fast = fastsim.track_scores(F, T, th)
        print(f"{name:9s}: fast {np.mean(fast):.4f}  official {np.mean(real):.4f}  corr {np.corrcoef(fast, real)[0,1]:.4f}  "
              f"mean |diff| {np.mean(np.abs(np.array(fast)-real)):.4f}")
