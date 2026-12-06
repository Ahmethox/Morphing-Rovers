"""Scoring chromosomes with the official simulator: on all 30 scenarios or on a subset, optionally in parallel.

The official udp.fitness(x) runs the 30 scenarios one after another. Our optimisers need many evaluations,
so we
  * evaluate on a *subset* of scenarios while searching (cheaper, noisy estimate of the true fitness), and
  * spread the scenarios over several processes (each process loads the maps once).
The score of one scenario is computed exactly like in udp.fitness: (1 + d/d0) * T/T_min.
"""

from __future__ import annotations

import importlib
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ALL_SCENARIOS = [(m, s) for m in range(6) for s in range(5)]

_udp = None          # one official problem object per process
_official = None


def _load():
    global _udp, _official
    if _udp is None:
        import torch
        torch.set_num_threads(1)               # parallelism comes from processes, not threads
        import esa_problem
        _udp = esa_problem.load_udp("morphing-rovers")
        _official = importlib.import_module("official.morphing-rovers")
    return _udp, _official


def scenario_positions(map_id: int, scenario_id: int) -> tuple[np.ndarray, np.ndarray]:
    """(landing site, sample position) of one scenario, as float arrays of length 2."""
    _, official = _load()
    row = official.SCENARIO_POSITIONS[map_id][scenario_id].numpy().astype(float)
    return row[:2], row[2:4]


def scenario_score(x, map_id: int, scenario_id: int) -> float:
    """Official score of one scenario. Time O(T * c) with T <= 500 steps and c = cost of one network pass."""
    import torch
    udp, official = _load()
    # inference_mode: no autograd bookkeeping in the official network; same numbers, ~15 % faster
    with torch.inference_mode():
        rover = official.Rover(np.asarray(x, dtype=float))
        d, t = udp.run_single_scenario(rover, map_id, scenario_id)
    return float((1 + d) * t)


def _job(args):
    x, m, s = args
    return scenario_score(x, m, s)


def _track_job(args):
    import fastsim                              # lazy: fastsim imports this module
    x, m, s, res = args
    return fastsim.build_tracks_from_rollouts(_load()[0], x, [(m, s)], res)[0]


class Evaluator:
    """Callable  ev(x, scenarios) -> mean score.  Counts how many scenario simulations were run."""

    def __init__(self, workers: int | None = None):
        self.workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
        self._pool = None
        self.simulations = 0

    def scores(self, x, scenarios=ALL_SCENARIOS) -> list[float]:
        """Official score of x on every scenario in the list (same order), in parallel."""
        self.simulations += len(scenarios)
        return self.map(_job, [(np.asarray(x, dtype=float), m, s) for m, s in scenarios])

    def candidate_scores(self, candidates, scenario) -> list[float]:
        """Official score of every candidate on one scenario (map, scenario), in parallel: the cheap first
        stage of a two-stage screening (scripts/screen_scenario.py, scripts/terminal_guidance.py)."""
        m, s = scenario
        self.simulations += len(candidates)
        return self.map(_job, [(np.asarray(c, dtype=float), m, s) for c in candidates])

    def map(self, fn, jobs: list) -> list:
        """fn over the jobs, in the worker pool (started on first use) unless there is only one."""
        if self.workers <= 1 or len(jobs) == 1:
            return [fn(j) for j in jobs]
        if self._pool is None:
            self._pool = ProcessPoolExecutor(self.workers, initializer=_load)
        return list(self._pool.map(fn, jobs))

    def rollout_tracks(self, x, scenarios=ALL_SCENARIOS, res: float = 0.25) -> list:
        """fastsim tracks along the paths the official rover with chromosome x drives, one per scenario,
        built in parallel (one official rollout + the terrain patches per scenario)."""
        self.simulations += len(scenarios)
        return self.map(_track_job, [(np.asarray(x, dtype=float), m, s, res) for m, s in scenarios])

    def __call__(self, x, scenarios=ALL_SCENARIOS) -> float:
        return float(np.mean(self.scores(x, scenarios)))

    def close(self):
        """Stop the worker processes (also done by the `with` block)."""
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
