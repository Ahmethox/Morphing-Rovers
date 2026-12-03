"""A terrain-aware morph policy: random terrain features + a linear read-out optimised by an ES.

Decision 7 showed that better *timing* of morphs could gain up to 14 %, and that this needs the terrain
ahead, which only the network's 89x89 view contains. Training the convolutions end-to-end is expensive
(Decision 8), so we use a classic trick (random features / "extreme learning machine"):

  1. Give the convolution layers and the free hidden neurons (2..39) *random, fixed* weights, wired so that
     the free neurons of h3 depend on the terrain view only (not on the rover state). Their activations
     phi(view) in R^38 are then a fixed function of the place, and can be computed once for every pixel of
     every track ("feature tracks").
  2. The morph output is linear in h3:
         out[0] = sum_j w_j * phi_j(view) - c * efficiency_prev + b
     (the efficiency travels on wire neuron 1, as in the threshold policy, which is the special case w = 0).
  3. Optimise the 40 numbers (w, c, b) with our (1+1)-ES on the fast simulator, in which the decision
     "morph iff out[0] > 0" is replayed with the pre-computed features.

The steering wires (neuron 0) are untouched, so the rover still drives straight to the target.
"""

from __future__ import annotations

import importlib

import numpy as np
import torch

import fastsim
import layout
from evaluate import ALL_SCENARIOS, scenario_positions

FREE = slice(2, 40)              # hidden neurons that carry terrain features


def random_feature_chromosome(x: np.ndarray, seed: int = 0, conv_scale: float = 8.0,
                              hidden_scale: float = 0.5, smooth: bool = False) -> np.ndarray:
    """Copy of x with random terrain-only features in the free neurons. Steering/morph wires untouched."""
    rng = np.random.default_rng(seed)
    y = np.array(x, dtype=float)
    layout.set_hyper(y, act_conv1=layout.TANH, act_conv2=layout.TANH)
    if smooth:                                   # average pooling: features change less with small shifts
        layout.set_hyper(y, pool1=layout.AVG_POOL, pool2=layout.AVG_POOL)
    for name in ["w_conv1", "w_conv2"]:
        b = layout.get_block(y, name)
        b[...] = rng.normal(0, conv_scale / np.sqrt(np.prod(b.shape[1:])), b.shape)
    for name in ["b_conv1", "b_conv2"]:
        layout.get_block(y, name)[...] = 0.0
    w = layout.get_block(y, "w_conv_h2")
    w[FREE] = rng.normal(0, hidden_scale / np.sqrt(256), w[FREE].shape)
    layout.get_block(y, "w_h1_h2")[FREE] = 0.0           # free h2 neurons ignore the state
    w = layout.get_block(y, "w_h2_h3")
    w[FREE] = 0.0
    w[FREE, FREE] = rng.normal(0, hidden_scale / np.sqrt(38), (38, 38))
    layout.get_block(y, "w_h3_h3")[...] = 0.0            # no memory
    for name in ["b_h2", "b_h3"]:
        layout.get_block(y, name)[FREE] = 0.0
    layout.get_block(y, "w_out")[0, FREE] = 0.0
    return y


def features(x: np.ndarray, views: np.ndarray) -> np.ndarray:
    """phi(view) for a batch of 89x89 views, computed with the official network. Returns (N, 38)."""
    off = importlib.import_module("official.morphing-rovers")
    net = off.Rover(np.asarray(x, dtype=float)).Control
    out = []
    with torch.no_grad():
        for i in range(0, len(views), 512):
            v = torch.tensor(views[i:i + 512], dtype=torch.float32).unsqueeze(1)
            state = torch.zeros(len(v), 9)
            _, _, h3 = net(v, state, torch.zeros(len(v), 40))
            out.append(h3[:, FREE].numpy())
    return np.concatenate(out)


def feature_tracks(udp, x, scenarios=ALL_SCENARIOS) -> list[np.ndarray]:
    """phi at every pixel of every straight track (same pixels as fastsim.build_tracks). O(L) extractions."""
    result = []
    for m, s in scenarios:
        start, goal = scenario_positions(m, s)
        delta = goal - start
        length = float(np.linalg.norm(delta))
        heading = float(np.arctan2(delta[1], delta[0]))
        views = []
        for t in range(int(np.ceil(length)) + 1):
            pos = torch.Tensor(start + delta * min(t / length, 1.0))
            views.append(udp.env.extract_local_view(pos, heading, m)[0].numpy().copy())
        result.append(features(x, np.array(views)))
    return result


def run_track(v: np.ndarray, length: float, a: np.ndarray, c: float) -> float:
    """fastsim.run_track, but the rover asks to morph iff a[p] - c * e_prev > 0 (a = w.phi + b per pixel)."""
    best_form = v.argmax(axis=0)
    last = v.shape[1] - 1
    pos, mode, cooldown, e_prev = 0.0, 0, 0, 0.0
    t_min = length / fastsim.MAX_V
    for step in range(fastsim.MAX_TIME):
        p = min(int(round(pos)), last)
        vel = v[mode, p]
        if cooldown == 0 and a[p] - c * e_prev > 0:
            new = best_form[p]
            if new != mode:
                cooldown = fastsim.COOLDOWN + 1
            mode = new
        if cooldown > 0:
            cooldown -= 1
        e_prev = vel
        pos += fastsim.MAX_V * vel
        if length - pos <= fastsim.RADIUS:
            return step / t_min
    remaining = max(length - pos, 0.0)
    return (1 + remaining / length) * fastsim.MAX_TIME / t_min


def cost(params: np.ndarray, velocities: list[np.ndarray], lengths: list[float], phis: list[np.ndarray]) -> float:
    """params = [w (38), c, b]. Mean fast-simulator score over the tracks. O(sum L * 38 + S * T)."""
    w, c, b = params[:38], params[38], params[39]
    return float(np.mean([run_track(v, L, phi @ w + b, c) for v, L, phi in zip(velocities, lengths, phis)]))


def apply(x: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Write the read-out into the morph output of the network: out[0] = w.h3[2:] - c * h3[1] + b."""
    y = np.array(x, dtype=float)
    out = layout.get_block(y, "w_out")
    out[0, FREE] = params[:38]
    out[0, 1] = -params[38]
    out[0, 0] = 0.0
    layout.get_block(y, "b_out")[0] = params[39]
    return y
