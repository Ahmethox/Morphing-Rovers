"""A fast 1-D surrogate of the official simulator for a rover that drives straight to its target.

Why
---
The official simulator costs ~0.3 s per scenario (a CNN pass + an image rotation per time step).
When the controller steers straight to the target, the rover's path is (almost) the segment from the
landing site to the sample, so the terrain it will stand on is known in advance. We pre-compute that
terrain once ("tracks") and then replay the official morphing / cooldown / velocity rules along the
segment with plain numpy. One evaluation of all 30 scenarios then takes milliseconds.

The rules replayed (same order as Rover.update_rover_state):
    1. the network sees the efficiency of the previous step, e_prev, and asks to morph if  e_prev < theta
    2. v = V(current form, terrain)                         (velocity of the form *before* morphing)
    3. if cooldown == 0 and morph asked: switch to the best form; if it is a new form, cooldown = 9
    4. if cooldown > 0: cooldown -= 1
    5. advance by 11 * v pixels; stop when within 6 pixels of the sample (score uses the step index)

theta = 1 gives the "always morph to the best form" policy; smaller theta means "only morph when the
current form is slow", which avoids wasting the cooldown on short terrain changes.

Approximation: the initial turn from heading east to the target is ignored and positions are rounded to
whole pixels along the segment. tests/test_fastsim.py checks the gap to the official simulator.
"""

from __future__ import annotations

import pickle

import numpy as np
import torch

from evaluate import ALL_SCENARIOS, scenario_positions
from masks import prepare_patches, velocity_prepared

MAX_V = 11.0            # official MAX_VELOCITY
COOLDOWN = 8            # official MODE_COOLDOWN
RADIUS = 6.0            # official SAMPLE_RADIUS
MAX_TIME = 500


class Track:
    """Terrain patches every 1 pixel along the straight segment of one scenario."""

    def __init__(self, length: float, patches: np.ndarray, res: float = 1.0):
        self.length = length                 # d0
        self.patches = patches               # (ceil(length / res)+1, 11, 11)
        self.res = res                       # pixels of path between two patches

    def velocities(self, forms: np.ndarray) -> np.ndarray:
        """v[i, p] = velocity of form i at patch p. The terrain part is prepared on the first call and kept,
        so repeated calls (one per optimiser evaluation) only do the k x N dot products."""
        prep = self.__dict__.get("_prepared")             # tracks pickled before this cache have none
        if prep is None:
            prep = self._prepared = prepare_patches(self.patches)
        return velocity_prepared(forms, *prep)

    def __getstate__(self):                  # do not pickle the cache (it is 4x larger than the patches)
        state = dict(self.__dict__)
        state.pop("_prepared", None)
        return state


def load_tracks(path: str = "results/tracks.pkl") -> list:
    """Tracks saved by an earlier run (build_tracks / build_tracks_from_rollouts), file closed after reading."""
    with open(path, "rb") as fh:
        return pickle.load(fh)


def build_tracks(udp, scenarios=ALL_SCENARIOS) -> list[Track]:
    """Pre-compute the tracks once. Time O(total length) official view extractions (~10 s for all 30)."""
    tracks = []
    for m, s in scenarios:
        start, goal = scenario_positions(m, s)
        delta = goal - start
        length = float(np.linalg.norm(delta))
        heading = float(np.arctan2(delta[1], delta[0]))
        patches = []
        for t in range(int(np.ceil(length)) + 1):
            pos = torch.Tensor(start + delta * min(t / length, 1.0))
            patches.append(udp.env.extract_local_view(pos, heading, m)[1].numpy().copy())
        tracks.append(Track(length, np.array(patches)))
    return tracks


def rollout_path(udp, x, map_id: int, scenario_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions and headings of the official rover with chromosome x (until arrival or 500 steps)."""
    import importlib
    off = importlib.import_module("official.morphing-rovers")
    rover = off.Rover(np.asarray(x, dtype=float))
    start = off.SCENARIO_POSITIONS[map_id][scenario_id][:2].clone()
    goal = off.SCENARIO_POSITIONS[map_id][scenario_id][2:4]
    rover.reset(start.clone())
    d0 = float((goal - start).norm())
    pos, ang = [start.numpy().astype(float)], [0.0]
    for _ in range(MAX_TIME):
        rv, mv = udp.env.extract_local_view(rover.position, rover.angle, map_id)
        rover.update_rover_state(rv, mv, goal - rover.position, d0)
        pos.append(rover.position.numpy().astype(float).copy())
        ang.append(float(rover.angle))
        if float((goal - rover.position).norm()) <= RADIUS:
            break
    # extend the polyline to the sample so that every pixel up to the goal has terrain
    pos.append(goal.numpy().astype(float))
    ang.append(ang[-1])
    return np.array(pos), np.array(ang)


def build_tracks_from_rollouts(udp, x, scenarios=ALL_SCENARIOS, res: float = 0.25) -> list[Track]:
    """Tracks along the path the official rover really drives (higher fidelity than the straight segment).

    With the straight-to-target controller the *geometry* of the path (a short turning arc, then a line to
    the sample) hardly depends on the forms or on the morph policy, only the speed along it does. So the
    terrain is sampled every pixel of arc length along the recorded path, with the rover's heading there.
    'length' is the arc length, the goal test is 'arc length left <= 6'.
    The official code rounds the position to whole pixels and the speed changes a lot between neighbouring
    pixels, so we sample every `res` = 0.25 px of arc length (4x more patches, much better fidelity).
    """
    tracks = []
    for m, s in scenarios:
        pos, ang = rollout_path(udp, x, m, s)
        seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        length = float(arc[-1])
        patches = []
        for t in range(int(np.ceil(length / res)) + 1):
            a = min(t * res, length)
            i = min(int(np.searchsorted(arc, a, side="right")) - 1, len(seg) - 1)
            frac = 0.0 if seg[i] == 0 else (a - arc[i]) / seg[i]
            p = pos[i] + frac * (pos[i + 1] - pos[i])
            heading = ang[i]          # official order: view + move use the angle *before* the turn update
            patches.append(udp.env.extract_local_view(torch.Tensor(p), heading, m)[1].numpy().copy())
        tracks.append(Track(length, np.array(patches), res))
    return tracks


def run_track(v: np.ndarray, length: float, theta: float = 1.0, res: float = 1.0, gate=None) -> float:
    """Replay one scenario. v[i, p] = velocity of form i at pixel p. Returns the official score.

    The rover asks to morph when the cooldown is over and its last speed e_prev < theta; the official rules
    then give it the best form for the terrain under it. `gate` (optional, bool (k, n)) adds a condition
    that depends on the place: the morph is only asked for when also gate[current form, p] is true. All
    our morph policies are of this form (threshold: gate = None; look-ahead rules: a precomputed gate), so
    they share this one loop. Time O(k n + MAX_TIME) per scenario (set-up: best form per pixel and the
    conversion below, both O(k n) and vectorised; then at most MAX_TIME steps), space O(k n).

    The loop works on Python lists, not on the numpy arrays: one step is a handful of scalar operations,
    and numpy *scalars* are several times slower than Python floats (same IEEE double arithmetic, so the
    results are identical); converting once costs O(k n) but makes the replay ~2x faster.
    """
    best_form = v.argmax(axis=0).tolist()
    rows = v.tolist()
    gate = gate.tolist() if gate is not None else None
    last = len(best_form) - 1
    pos, mode, cooldown, e_prev = 0.0, 0, 0, 0.0
    t_min = length / MAX_V
    for step in range(MAX_TIME):
        p = min(int(round(pos / res)), last)
        vel = rows[mode][p]
        if cooldown == 0 and e_prev < theta and (gate is None or gate[mode][p]):
            new = best_form[p]
            if new != mode:
                cooldown = COOLDOWN + 1
            mode = new
        if cooldown > 0:
            cooldown -= 1
        e_prev = vel
        pos += MAX_V * vel
        if length - pos <= RADIUS:
            return step / t_min
    remaining = max(length - pos, 0.0)
    return (1 + remaining / length) * MAX_TIME / t_min


def run_track_lookahead(v: np.ndarray, length: float, theta: float = 1.0, window: float = 0.0,
                        res: float = 1.0) -> float:
    """Like run_track, but the rover only asks to morph when the morph pays off over the next `window` pixels.

    The official rules fix *which* form a morph gives (the best form for the terrain under the rover,
    best[p]); the network only decides *when*. This policy asks to morph iff e_prev < theta and
        mean speed of best[p] over [p, p + window]  >  mean speed of the current form over the same pixels,
    i.e. it skips morphs into a form that is only briefly better. window = 0 is exactly run_track.

    Models a morph policy that can see the terrain ahead (the network's view reaches ~44 px), to measure how
    much of the DP gap (Decision 7) a limited look-ahead recovers. The window means are prefix sums and the
    condition becomes a gate of run_track, so one replay is still O(MAX_TIME) after an O(k L) set-up.
    """
    if window <= 0:
        return run_track(v, length, theta, res)
    k, n = v.shape
    w = max(1, int(round(window / res)))
    csum = np.concatenate([np.zeros((k, 1)), np.cumsum(v, axis=1)], axis=1)
    cols = np.arange(n)
    hi = np.minimum(cols + w + 1, n)
    ahead = (csum[:, hi] - csum[:, cols]) / (hi - cols)                   # (k, n) window means
    gate = ahead[v.argmax(axis=0), cols] > ahead                          # best form better ahead than form i
    return run_track(v, length, theta, res, gate)


def optimal_schedule_steps(v: np.ndarray, length: float) -> int:
    """Dynamic programming: fewest steps to cross one track with the *best possible* morph timing.

    The rover may ask to morph at any step (not only when slow): an upper bound on what any morph
    policy - however clever - can achieve with these forms. Positions are rounded to whole pixels.

    State (p, mode, c): pixel p, current form, remaining cooldown c in 0..8.
        steps(p, mode, c) = 0                               if length - p <= RADIUS
                          = 1 + min over allowed decisions of steps(p', mode', c')
        with p' = p + round(11 * v[mode, p]) (> p because v >= 1/9), and decisions
        c > 0:  keep form,                   c' = c - 1
        c = 0:  keep form                    c' = 0
                or morph to best[p] != mode, c' = COOLDOWN
    p' > p, so the states form a DAG and we fill the table from the end of the track backwards.
    Time O(L * k * COOLDOWN), space O(L * k * COOLDOWN).
    """
    k, n = v.shape
    best = v.argmax(axis=0)
    big = 10 ** 9
    steps = np.full((n + 1, k, COOLDOWN + 1), big, dtype=np.int64)
    for p in range(n - 1, -1, -1):
        if length - p <= RADIUS:
            steps[p] = 0
            continue
        for mode in range(k):
            nxt = min(p + max(1, int(round(MAX_V * v[mode, p]))), n - 1)
            for c in range(COOLDOWN + 1):
                if c > 0:
                    steps[p, mode, c] = 1 + steps[nxt, mode, c - 1]
                    continue
                stay = steps[nxt, mode, 0]
                morph = steps[nxt, best[p], COOLDOWN] if best[p] != mode else big
                steps[p, mode, 0] = 1 + min(stay, morph)
    return int(steps[0, 0, 0])


def track_scores(forms: np.ndarray, tracks: list[Track], theta: float = 1.0) -> list[float]:
    """Fast-simulator score of every track with the threshold policy. O(sum of L * k * 121) + O(S * T)."""
    return [run_track(tr.velocities(forms), tr.length, theta, getattr(tr, 'res', 1.0)) for tr in tracks]


def cost(forms: np.ndarray, tracks: list[Track], theta: float = 1.0) -> float:
    """Mean surrogate score over the tracks (lower is better, like the official fitness)."""
    return float(np.mean(track_scores(forms, tracks, theta)))
