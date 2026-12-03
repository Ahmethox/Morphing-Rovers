"""Can the network fit the oracle data at all? Offline training on the oracle rollouts only."""
import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np, torch
import esa_problem, imitation
torch.set_num_threads(8)
udp = esa_problem.load_udp("morphing-rovers")
plans = json.load(open("results/plans.json"))
x0 = np.load("results/best_tuned.npy")
cache = Path("results/oracle_data.npz")
if cache.exists():
    d = np.load(cache); data = (d["v"].astype(np.float32), d["s"], d["y"])
else:
    data, sc = imitation.collect(udp, x0, plans, use_oracle=True)
    np.savez(cache, v=data[0].astype(np.float16), s=data[1], y=data[2])
v, s, y = data
straight = np.clip(4 * s[:, 2], -1, 1)
print(f"samples {len(y)}; target var {y.var():.4f}; straight-controller mse {np.mean((straight-y)**2):.4f}; "
      f"share |y|=1: {np.mean(np.abs(y) > 0.999):.2f}; share straight saturated: {np.mean(np.abs(straight) > 0.999):.2f}")
import itertools
for conv_scale, train_gain in [(8.0, False), (8.0, True)]:
    x = imitation.prepare(x0, scale=0.02, conv_scale=conv_scale)
    t = time.time()
    x = imitation.train(x, (v, s, y), epochs=40, lr=1e-3, batch=64, train_gain=train_gain,
                        log=lambda m: print(m) if m.split()[1].split("/")[0] in ("1", "10", "20", "30", "40") else None)
    np.save(f"results/fit_{conv_scale}_{train_gain}.npy", x)
    print(f"conv_scale {conv_scale} train_gain {train_gain}: {time.time()-t:.0f}s", flush=True)
