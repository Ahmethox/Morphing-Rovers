"""Rover paths of a chromosome, recorded with the official simulator (for the path figure and the animation).

The official `Record` class stores, at every time step of `run_single_scenario`, the position, the active
form (mode), the heading and the speed factor ("mode efficiency") of the rover. We only collect those lists
into numpy arrays; the simulation itself is the unchanged official code, so the score of a recorded path is
exactly the official score of that scenario.

Time: one official scenario per path, O(T * c) with T <= 500 steps. Space: O(T) per path.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

import evaluate

MAX_STEPS = 500      # official SIM_TIME_STEPS: a run that is not finished after 500 steps ends there
COOLDOWN = 8         # official MODE_COOLDOWN = int(89 / 11): steps after a form change in which no morph is possible


@dataclass
class RoverPath:
    """One official run: the rover's state after every time step, plus the official result (d, T/T_min)."""
    map_id: int
    scenario_id: int
    xy: np.ndarray            # (n, 2) positions, n = steps driven + 1 (the landing site is row 0)
    mode: np.ndarray          # (n,)  active form 0..3 at every position
    efficiency: np.ndarray    # (n,)  speed factor of the active form on the terrain below, in [0, 1]
    start: np.ndarray         # landing site
    goal: np.ndarray          # sample position
    d: float                  # official normalised end distance (0 when the sample was reached)
    t: float                  # official normalised time T / T_min
    speeds: np.ndarray | None = None   # (n-1, 4) speed factor of every form on the terrain of each step

    @property
    def score(self) -> float:
        """Official score of the scenario: (1 + d) * T / T_min."""
        return (1.0 + self.d) * self.t

    @property
    def reached(self) -> bool:
        """True when the rover came within the sample radius (the official d is then exactly 0)."""
        return self.d == 0.0

    @property
    def outcome(self) -> str:
        """How the run ended: 'reached', 'time over' (500 steps), or 'left the area' (the rover crossed the
        border of the allowed area, which also ends the run and counts as the maximum time)."""
        if self.reached:
            return "reached"
        return "time over" if len(self.xy) - 1 >= MAX_STEPS else "left the area"

    @property
    def best_steps(self) -> np.ndarray:
        """(n-1,) True for every step driven in the form that was fastest on that step's terrain (needs speeds)."""
        active = self.speeds[np.arange(len(self.speeds)), self.mode[:-1]]
        return active >= self.speeds.max(axis=1)

    @property
    def locked_steps(self) -> np.ndarray:
        """(n-1,) True for every step on which the rover could not morph: a form change happened in one of
        the COOLDOWN steps before it (the cooldown is not recorded, it follows from the forms)."""
        changed = np.r_[False, self.mode[1:] != self.mode[:-1]]          # changed[v]: new form after step v
        n = len(self.mode) - 1
        return np.array([changed[max(1, v - COOLDOWN):v].any() for v in range(1, n + 1)], dtype=bool)

    @property
    def in_best_form(self) -> float:
        """Share of the steps driven in the fastest form."""
        return float(np.mean(self.best_steps))

    @property
    def switches(self) -> int:
        """How many times the rover changed its form."""
        return int(np.count_nonzero(np.diff(self.mode)))


def record(x, map_id: int, scenario_id: int) -> RoverPath:
    """Drive one scenario with the official simulator and keep the whole path."""
    import torch
    udp, official = evaluate._load()
    rec = official.Record()
    speeds = []
    with torch.inference_mode():
        rover = official.Rover(np.asarray(x, dtype=float))
        calc = rover.velocity_calculation

        def calc_and_log(mode_view):          # the official call, plus the speed of the other three forms
            speeds.append([float(official.velocity_function(f, mode_view)) for f in rover.form_masks])
            return calc(mode_view)

        rover.velocity_calculation = calc_and_log
        d, t = udp.run_single_scenario(rover, map_id, scenario_id, detailed_results=rec)
    data = rec[map_id][scenario_id]
    start, goal = evaluate.scenario_positions(map_id, scenario_id)
    return RoverPath(map_id, scenario_id,
                     xy=np.column_stack([data["x"], data["y"]]).astype(float),
                     mode=np.asarray(data["mode"], dtype=int),
                     efficiency=np.asarray(data["mode_efficiency"], dtype=float),
                     start=start, goal=goal, d=float(d), t=float(t), speeds=np.array(speeds, dtype=float))


def record_new(x, map_id: int, start, goal) -> RoverPath:
    """Like record, on a new scenario of map `map_id` (heldout.scenario_slot: same official simulator)."""
    import heldout
    with heldout.scenario_slot(map_id, start, goal) as s:
        path = record(x, map_id, s)
    path.start, path.goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    path.scenario_id = -1                                     # not an official scenario
    return path


def _record_job(args):
    x, m, s = args
    return record(x, m, s)


def record_all(x, scenarios=evaluate.ALL_SCENARIOS, workers: int | None = None) -> list[RoverPath]:
    """Paths of every scenario in the list, recorded in parallel (same order as `scenarios`)."""
    with evaluate.Evaluator(workers) as ev:
        return ev.map(_record_job, [(np.asarray(x, dtype=float), m, s) for m, s in scenarios])


def load_submission(path: str = "submission/morphing-rovers.json") -> np.ndarray:
    """The decision vector of a submission file written by scripts/make_submission.py."""
    with open(path, encoding="utf-8") as fh:
        return np.asarray(json.load(fh)[0]["decisionVector"], dtype=float)


def heightmap(map_id: int) -> np.ndarray:
    """The (blurred) official height map, flipped so that row y is the simulator's y coordinate.

    Row 0 of the image is the top of the map, so after the flip the map can be drawn with origin='lower' and
    the simulator's (x, y) coordinates. `heightmap(m)[y, x]` is image row H - 1 - y; the simulator reads row
    H - y, one pixel away, which does not matter for a picture of a 2 800-pixel map.
    """
    udp, _ = evaluate._load()
    return np.flipud(udp.env.heightmaps[map_id].numpy())
