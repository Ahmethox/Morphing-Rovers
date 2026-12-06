"""Held-out scenarios: new landing sites and samples on the six official maps, never used for tuning.

The competition scores 30 fixed scenarios, and every number we tuned was chosen on exactly those 30, so the
official fitness cannot tell how much of an improvement is real skill and how much is fitted to them. Here we
draw new (start, sample) pairs on the same maps and run the *unchanged* official simulator on them: the
official code reads the positions from the module table SCENARIO_POSITIONS, so we write a new pair into one
slot, call `udp.run_single_scenario`, and put the old values back. (`esa_problem.load_udp` loads the official
file as its own module instance, so the table must be the one that `run_single_scenario` itself reads.)

Time: one held-out scenario = one official run, O(T * c). Drawing the scenarios is O(n) expected.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

import evaluate

MIN_DISTANCE = 250.0      # px: like the official scenarios (their T_min ranges from 22 to 317 steps)
MAX_DISTANCE = 3500.0
MARGIN = 10.0             # px kept between the points and the border of the allowed area


def allowed_box(map_id: int) -> tuple[float, float, float, float]:
    """(xmin, xmax, ymin, ymax) of the area the official code allows on a map, minus MARGIN."""
    udp, official = evaluate._load()
    height, width = udp.env.heightmap_sizes[map_id]
    b = official.MIN_BORDER_DISTANCE + MARGIN
    return b, width - b, b, height - b


def official_distances() -> np.ndarray:
    """Start-to-sample distances (px) of the 30 official scenarios."""
    return np.array([np.linalg.norm(b - a) for a, b in
                     (evaluate.scenario_positions(m, s) for m, s in evaluate.ALL_SCENARIOS)])


def random_scenarios(per_map: int = 10, seed: int = 2026,
                     lengths: str = "uniform") -> list[tuple[int, np.ndarray, np.ndarray]]:
    """per_map random (map_id, start, goal) triples per map, reproducible from the seed.

    The start is uniform in the allowed area and the direction uniform; the goal must be inside the allowed
    area too. lengths = "uniform": distance uniform in [MIN, MAX], the whole triple redrawn until it fits
    (simple, but long routes fit less often, so the set is biased towards short routes).
    lengths = "official": distance = an official distance x uniform(0.9, 1.1), kept fixed while only the start
    and the direction are redrawn, so the lengths follow the official ones.
    """
    rng = np.random.default_rng(seed)
    pool = official_distances() if lengths == "official" else None
    out = []
    for m in range(6):
        x0, x1, y0, y1 = allowed_box(m)
        while sum(1 for s in out if s[0] == m) < per_map:
            if pool is None:                                  # (order of the draws kept: same scenarios as before)
                start = rng.uniform([x0, y0], [x1, y1])
                angle, dist = rng.uniform(0, 2 * np.pi), rng.uniform(MIN_DISTANCE, MAX_DISTANCE)
                tries = [(start, angle)]
            else:
                dist = rng.choice(pool) * rng.uniform(0.9, 1.1)
                tries = ((rng.uniform([x0, y0], [x1, y1]), rng.uniform(0, 2 * np.pi)) for _ in range(1000))
            for start, angle in tries:
                goal = start + dist * np.array([np.cos(angle), np.sin(angle)])
                if x0 <= goal[0] <= x1 and y0 <= goal[1] <= y1:
                    out.append((m, start, goal))
                    break
    return out


def scenario_table():
    """The SCENARIO_POSITIONS tensor (6 maps x 5 scenarios x [start x, start y, goal x, goal y]) that the
    problem object's run_single_scenario reads (a global of the module instance it was loaded from)."""
    udp, _ = evaluate._load()
    return udp.run_single_scenario.__func__.__globals__["SCENARIO_POSITIONS"]


@contextmanager
def scenario_slot(map_id: int, start, goal):
    """`with scenario_slot(m, start, goal) as s:` official scenario (m, s) has this start and goal inside the
    block; the official table is restored afterwards, also after an error."""
    import torch
    slot = scenario_table()[map_id][0]
    saved = slot.clone()
    slot[:] = torch.tensor([start[0], start[1], goal[0], goal[1]], dtype=slot.dtype)
    try:
        yield 0
    finally:
        slot[:] = saved


def run(x, map_id: int, start, goal) -> tuple[float, float]:
    """Official result (d/d0, T/T_min) of chromosome x on a new scenario of map `map_id` (d = 0: reached)."""
    import torch
    udp, official = evaluate._load()
    with scenario_slot(map_id, start, goal) as s, torch.inference_mode():
        rover = official.Rover(np.asarray(x, dtype=float))
        d, t = udp.run_single_scenario(rover, map_id, s)
    return float(d), float(t)


def score(x, map_id: int, start, goal) -> float:
    """Official score (1 + d/d0) * T/T_min of chromosome x on a new scenario of map `map_id`."""
    d, t = run(x, map_id, start, goal)
    return (1 + d) * t


def _run_job(args):
    x, m, start, goal = args
    return run(x, m, start, goal)


def results(ev: evaluate.Evaluator, x, scenarios) -> list[tuple[float, float]]:
    """(d/d0, T/T_min) of x on every held-out scenario, in parallel with the evaluator's worker processes."""
    ev.simulations += len(scenarios)
    return ev.map(_run_job, [(np.asarray(x, dtype=float), m, a, b) for m, a, b in scenarios])
