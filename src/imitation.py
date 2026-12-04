"""Teach the network to steer around slow terrain by imitating a Dijkstra oracle (DAgger).

Decision 6 showed that following a Dijkstra path through fast terrain beats driving straight. The network
cannot run Dijkstra, but it sees the 89x89 terrain around the rover, so it can learn *local* rules like
"turn away from the rough patch ahead". We train it by supervised learning:

    oracle(position) = heading towards the point 30 px ahead on the Dijkstra path closest to the rover
    target turn      = clip((oracle heading - rover heading) / (pi/4), -1, 1)   (the network's angle output)

DAgger (Dataset Aggregation, Ross et al. 2011):
    D <- states visited by the oracle, labelled by the oracle
    repeat:
        train the network on D (mean squared error, our own Adam)
        run the *network* in the official simulator, label every visited state with the oracle, D <- D + new
    keep the network with the best official fitness

Without the second step the network only sees states on the oracle's path; once it makes a small mistake it
is in states it never saw. DAgger adds exactly those states.

The hand-made "wires" (neurons 0 and 1: angle and efficiency, Decision 1/4) are frozen, so the network starts
as the straight controller and only learns a correction on top of it. The morph output is frozen too.
"""

from __future__ import annotations

import importlib

import numpy as np
import torch

import layout

LOOKAHEAD = 30.0
FROZEN = 2                      # hidden neurons 0 and 1 are the hand-made wires


def _official():
    return importlib.import_module("official.morphing-rovers")


# ---------------------------------------------------------------------------------------------- oracle
def oracle_heading(position: np.ndarray, path: np.ndarray, lookahead: float = LOOKAHEAD) -> float:
    """Heading from `position` to the first path point >= lookahead px away after the closest path point."""
    k = int(np.argmin(np.linalg.norm(path - position, axis=1)))
    d = np.linalg.norm(path[k:] - position, axis=1)
    far = np.flatnonzero(d >= lookahead)
    target = path[k + far[0]] if len(far) else path[-1]
    return float(np.arctan2(target[1] - position[1], target[0] - position[0]))


def turn_target(position, angle, path) -> float:
    """The steering output (in [-1, 1], 1 = +45 degrees) that turns the rover towards the oracle heading."""
    diff = (oracle_heading(position, path) - angle + np.pi) % (2 * np.pi) - np.pi
    return float(np.clip(diff / (np.pi / 4), -1.0, 1.0))


# ---------------------------------------------------------------------------------------------- data
def rollout(udp, x, map_id, scenario_id, path, use_oracle: bool):
    """Run one scenario in the official simulator and record (view, state, oracle turn) at every step.

    use_oracle=True: the rover is steered by the oracle (first DAgger round), otherwise by its network.
    Returns (views, states, targets, official score of the run).
    """
    off = _official()
    rover = off.Rover(np.asarray(x, dtype=float))
    views, states, targets = [], [], []
    control = rover.Control

    def recording_control(landscape, state, past):          # capture the exact network inputs
        views.append(landscape.numpy().copy())
        states.append(state.numpy().copy())
        targets.append(turn_target(rover.position.numpy(), rover.angle, path))
        mode, turn, latent = control(landscape, state, past)
        if use_oracle:
            turn = torch.Tensor([targets[-1]])
        return mode, turn, latent

    rover.Control = recording_control
    start = off.SCENARIO_POSITIONS[map_id][scenario_id][:2].clone()
    goal = off.SCENARIO_POSITIONS[map_id][scenario_id][2:4]
    rover.reset(start)
    d0 = float((goal - start).norm())
    t_min = d0 / off.MAX_VELOCITY
    h, w = udp.env.heightmap_sizes[map_id]
    lo = off.MIN_BORDER_DISTANCE
    score = None
    for t in range(off.SIM_TIME_STEPS):
        rv, mv = udp.env.extract_local_view(rover.position, rover.angle, map_id)
        rover.update_rover_state(rv, mv, goal - rover.position, d0)
        dist = float((goal - rover.position).norm())
        p = rover.position
        if not (lo <= p[0] <= w - lo and lo <= p[1] <= h - lo):
            score = (1 + dist / d0) * off.MAX_TIME / t_min
            break
        if dist <= off.SAMPLE_RADIUS:
            score = t / t_min
            break
    if score is None:
        score = (1 + dist / d0) * off.MAX_TIME / t_min
    return np.array(views), np.array(states), np.array(targets, dtype=np.float32), float(score)


def collect(udp, x, plans, use_oracle: bool):
    """Roll out all planned scenarios. Returns the stacked data set and the mean score of the runs."""
    V, S, Y, scores = [], [], [], []
    for plan in plans:
        path = np.array(plan["path"])
        v, s, y, sc = rollout(udp, x, plan["map"], plan["scenario"], path, use_oracle)
        V.append(v); S.append(s); Y.append(y); scores.append(sc)
    return (np.concatenate(V), np.concatenate(S), np.concatenate(Y)), float(np.mean(scores))


# ---------------------------------------------------------------------------------------------- training
def prepare(x: np.ndarray, seed: int = 0, scale: float = 0.05, conv_scale: float = 1.0) -> np.ndarray:
    """Give the free neurons small random weights (zeros would have zero gradient) and smooth conv activations."""
    rng = np.random.default_rng(seed)
    x = np.array(x, dtype=float)
    layout.set_hyper(x, act_conv1=layout.TANH, act_conv2=layout.TANH)
    for name in ["w_conv1", "w_conv2"]:
        b = layout.get_block(x, name)
        b[...] = rng.normal(0, conv_scale / np.sqrt(np.prod(b.shape[1:])), b.shape)
    for name in ["w_conv_h2", "w_h1_h2", "w_h2_h3", "w_h1"]:
        b = layout.get_block(x, name)
        b[FROZEN:] = rng.normal(0, scale, b[FROZEN:].shape)
    layout.get_block(x, "w_out")[1, FROZEN:] = rng.normal(0, scale, 40 - FROZEN)
    return x


def _grad_masks(net, train_gain: bool = False) -> dict:
    """1 where a parameter may learn, 0 where it is frozen (wires, morph output, recurrence)."""
    masks = {}
    for name, p in net.named_parameters():
        m = torch.ones_like(p)
        if name in ("inp.weight", "inp.bias", "lin3.weight", "lin3.bias", "lin2.weight",
                    "lin4.weight", "lin4.bias"):
            m[:FROZEN] = 0                       # rows of the wire neurons
        if name == "recurr.weight":
            m[:] = 0                             # no memory: keeps the policy a function of the current state
        if name == "output.weight":
            m[0] = 0                             # morph command
            m[1, :FROZEN] = 0                    # keep the proportional steering gain
            if train_gain:
                m[1, 0] = 1
        if name == "output.bias":
            m[0] = 0
        masks[name] = m
    return masks


def train(x: np.ndarray, data, epochs: int = 20, lr: float = 1e-3, batch: int = 128, seed: int = 0,
          log=print, train_gain: bool = False) -> np.ndarray:
    """Minimise mean (network turn - oracle turn)^2 with mini-batch Adam (written out by hand).

    Time O(epochs * |D| * c), space O(|D| * 89 * 89).
    """
    off = _official()
    torch.manual_seed(seed)
    rover = off.Rover(np.asarray(x, dtype=float))
    net = rover.Control
    for p in net.parameters():
        p.requires_grad_(True)
    masks = _grad_masks(net, train_gain)
    params = dict(net.named_parameters())
    m1 = {k: torch.zeros_like(p) for k, p in params.items()}
    m2 = {k: torch.zeros_like(p) for k, p in params.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    views, states, targets = (torch.tensor(a) for a in data)
    views = views.unsqueeze(1)                    # (N, 1, 89, 89)
    n = len(targets)
    step = 0
    for epoch in range(epochs):
        order = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch):
            idx = order[i:i + batch]
            past = torch.zeros(len(idx), 40)
            _, turn, _ = net(views[idx], states[idx], past)
            loss = torch.mean((turn - targets[idx]) ** 2)
            for p in params.values():
                p.grad = None
            loss.backward()
            step += 1
            with torch.no_grad():                 # Adam update, frozen entries masked out
                for k, p in params.items():
                    g = p.grad * masks[k]
                    m1[k] = b1 * m1[k] + (1 - b1) * g
                    m2[k] = b2 * m2[k] + (1 - b2) * g * g
                    mhat = m1[k] / (1 - b1 ** step)
                    vhat = m2[k] / (1 - b2 ** step)
                    p -= lr * mhat / (torch.sqrt(vhat) + eps) * masks[k]
                    p.clamp_(-100, 100)
            total += float(loss) * len(idx)
        if log:
            log(f"  epoch {epoch + 1}/{epochs}: mse {total / n:.4f}")
    for p in net.parameters():
        p.requires_grad_(False)
    return np.array(rover.chromosome, dtype=float)
