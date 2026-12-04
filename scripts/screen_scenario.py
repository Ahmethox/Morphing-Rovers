"""Two-stage screening: try to collect one missed sample without losing elsewhere (map 5 / scenario 5).

The map 5 / scenario 5 sample lies 1.6 px outside the allowed area, so it is only collected if the rover's
last step ends in a ~4.4 px strip (see "Finding" in docs/DECISIONS.md) — a matter of luck. Because the
objective is so rough (Decision 13), tiny perturbations of the masks give the rover slightly different paths,
i.e. new draws of that lottery. Screening:
    stage 1 (cheap): N perturbations of relative size eps, each scored only on the target scenario
                     (parallel, ~1 official scenario each);
    stage 2 (exact): the candidates that collect the sample are scored on all 30 scenarios;
the best one is kept only if it beats the start on all 30 (so the result can never be worse).
Time O(N · T · c / workers + K · 30 · T · c), K = candidates passing stage 1.

usage: python scripts/screen_scenario.py <start .npy> <N> <eps> <out .npy> [map=4] [scenario=4] [seed=0]
(map and scenario are 0-based: map 5 / scenario 5 = 4 4)
"""
import sys, time
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import layout
from evaluate import Evaluator, scenario_score, _job  # _job: one (x, map, scenario) simulation

if __name__ == "__main__":
    x0, n, eps, out = np.load(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    m = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    s = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    rng = np.random.default_rng(int(sys.argv[7]) if len(sys.argv) > 7 else 0)
    forms0 = layout.masks(x0).copy()

    def perturb():
        y = x0.copy()
        forms = forms0 * (1 + eps * rng.standard_normal(forms0.shape))
        forms = np.clip(forms, -100, 100)
        forms[:, 5, 5] = np.maximum(forms[:, 5, 5], 1e-16)
        layout.set_masks(y, forms)
        return y

    t0 = time.time()
    with Evaluator() as ev:
        f0 = ev(x0)
        s0 = scenario_score(x0, m, s)
        print(f"start: all 30 {f0:.4f}, target scenario {s0:.4f}", flush=True)
        cands = [perturb() for _ in range(n)]
        target = ev._map(_job, [(y, m, s) for y in cands])
        ev.simulations += n
        # a missed sample scores (1 + d/d0) * 500 / T_min; collecting it means T < 500 steps and no penalty,
        # i.e. a clearly lower score (a slightly smaller final distance is not enough)
        passed = [y for y, v in zip(cands, target) if v < 0.98 * s0]
        print(f"stage 1: {len(passed)} of {n} candidates collect the target sample "
              f"(best {min(target):.4f}) in {time.time() - t0:.0f}s", flush=True)
        best, best_f = x0, f0
        for y in passed:
            f = ev(y)
            print(f"  stage 2 candidate: all 30 {f:.4f}", flush=True)
            if f < best_f:
                best, best_f = y, f
    np.save(out, best)
    print(f"result: {best_f:.4f} (start {f0:.4f}), {ev.simulations} scenario simulations, "
          f"{time.time() - t0:.0f}s")
