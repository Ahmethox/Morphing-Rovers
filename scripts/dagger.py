"""DAgger: imitate the Dijkstra oracle with the rover's network. Keeps the best chromosome (official fitness).

usage: python scripts/dagger.py <rounds> <epochs per round> [lr] [init scale]
"""
import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np
import torch
import esa_problem, imitation
from evaluate import Evaluator

if __name__ == "__main__":
    rounds, epochs = int(sys.argv[1]), int(sys.argv[2])
    lr = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
    scale = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
    torch.set_num_threads(8)
    udp = esa_problem.load_udp("morphing-rovers")
    plans = json.load(open("results/plans.json"))
    x0 = np.load("results/best_tuned.npy")
    x = imitation.prepare(x0, scale=scale, conv_scale=8.0)
    t = time.time()
    data, oracle_score = imitation.collect(udp, x, plans, use_oracle=True)
    print(f"oracle rollouts: score {oracle_score:.4f}, {len(data[2])} samples ({time.time()-t:.0f}s)", flush=True)
    best_x, best_f = x0, None
    with Evaluator() as ev:
        best_f = ev(x0)
        print(f"start (straight controller): {best_f:.4f}", flush=True)
        for r in range(rounds):
            t = time.time()
            x = imitation.train(x, data, epochs=epochs, lr=lr, seed=r, batch=64)
            f = ev(x)
            print(f"round {r+1}: official fitness {f:.4f} (train {time.time()-t:.0f}s)", flush=True)
            if f < best_f:
                best_x, best_f = x, f
                np.save("results/best_dagger.npy", best_x)
            if r + 1 < rounds:
                new, score = imitation.collect(udp, x, plans, use_oracle=False)
                data = tuple(np.concatenate([a, b]) for a, b in zip(data, new))
                print(f"  network rollouts: {score:.4f}, data set now {len(data[2])} samples", flush=True)
    print(f"best: {best_f:.4f}  udp.fitness: {udp.fitness(best_x)[0]:.4f}")
