"""Theory vs measurement: running time of our main building blocks as the input grows.

For each block we fit the slope of log(time) against log(size) and compare it with the complexity claimed
in the README:
    velocity_matrix(N patches)              O(k N 121)          -> slope 1
    velocity_prepared (terrain part cached) O(k N 121)          -> slope 1, smaller constant
    fastsim.run_track(track of L pixels)     O(kL + min(L, T))   -> slope 1 (the loop until the 500-step cap,
                                                                    then only the O(kL) set-up grows)
    fastsim.optimal_schedule_steps(L)        O(L k 9)            -> slope 1
    pathplan.dijkstra(V nodes, 8 V edges)    O((V + E) log V)    -> slope slightly above 1
    official evaluation (S scenarios)        O(S T c)            -> slope 1
Writes results/scaling.csv and docs/img/scaling.png.
"""
import time, csv
from pathlib import Path
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import controller, fastsim, masks, pathplan
from evaluate import Evaluator, ALL_SCENARIOS


def timed(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t)
    return best


def grid_graph(side):
    n = side * side
    rng = np.random.default_rng(side)
    cost = rng.uniform(0.1, 1.0, (n, 8))

    def neighbours(u):
        i, j = divmod(u, side)
        for m, (dx, dy) in enumerate(pathplan.MOVES):
            a, b = i + dx, j + dy
            if 0 <= a < side and 0 <= b < side:
                yield a * side + b, cost[u, m]
    return n, neighbours


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    forms = rng.normal(1, 3, (4, 11, 11))
    rows = []
    for n in [1000, 2000, 4000, 8000, 16000, 32000]:
        P = rng.normal(1, 3, (n, 11, 11))
        rows.append(("velocity_matrix", n, timed(lambda: masks.velocity_matrix(forms, P))))
        prep = masks.prepare_patches(P)                     # terrain part cached, as in Track.velocities
        rows.append(("velocity_prepared", n, timed(lambda: masks.velocity_prepared(forms, *prep))))
    for L in [125, 250, 500, 1000, 2000, 4000]:
        # speed ~0.18 * 11 = 2 px per step: up to L ~ 1000 the rover arrives, beyond that the 500-step cap
        # stops the loop and only the small O(kL) set-up still grows: only the uncapped sizes give the slope
        v = rng.uniform(0.12, 0.25, (4, L + 1))
        rows.append(("fastsim_run_track", L, timed(lambda: fastsim.run_track(v, float(L), 0.5))))
        rows.append(("dp_morph_schedule", L, timed(lambda: fastsim.optimal_schedule_steps(v, float(L)), 1)))
    for side in [20, 40, 80, 160]:
        n, nb = grid_graph(side)
        rows.append(("dijkstra", n, timed(lambda: pathplan.dijkstra(n, nb, 0, n - 1), 1)))
    x = controller.steering_chromosome()
    if __name__ == "__main__":
        with Evaluator(workers=1) as ev:
            ev(x, ALL_SCENARIOS[:1])                         # warm-up: loads the maps once (not timed)
            for s in [1, 2, 4, 8]:
                rows.append(("official_eval_1_worker", s, timed(lambda: ev(x, ALL_SCENARIOS[:s]), 1)))

    Path("results").mkdir(exist_ok=True)
    with open("results/scaling.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["block", "size", "seconds"]); w.writerows(rows)

    blocks = list(dict.fromkeys(r[0] for r in rows))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    print(f"{'block':26s} {'fitted slope':>12s}")
    for b in blocks:
        sz = np.array([r[1] for r in rows if r[0] == b], float)
        tt = np.array([r[2] for r in rows if r[0] == b], float)
        if b == "fastsim_run_track":
            keep = sz <= 1000
            ax.loglog(sz[~keep], tt[~keep], "x", color="gray")
            sz, tt = sz[keep], tt[keep]
        slope = np.polyfit(np.log(sz), np.log(tt), 1)[0]
        print(f"{b:26s} {slope:12.2f}")
        ax.loglog(sz, tt, "o-", label=f"{b} (slope {slope:.2f})")
    ax.set_xlabel("input size (patches / pixels / nodes / scenarios)")
    ax.set_ylabel("seconds")
    ax.set_title("Measured running time vs input size (log-log)")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout(); fig.savefig("docs/img/scaling.png", dpi=120)
