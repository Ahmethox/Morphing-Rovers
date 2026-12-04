"""Does the network's view contain what a look-ahead morph rule needs? (Decision 14, second part)

The rule "morph iff the *current* form is slow on average within +-16 px of the rover" needs no heading
(symmetric window) and gives 2.02 on the fast simulator (threshold policy: 2.153). The network would have to
predict, from its 89x89 view, the mean speed of each form around the rover. We test how well that can be
predicted with a linear model (as a read-out layer would), training on the even and testing on the odd tracks:

    random  : the 38 random tanh terrain features of morphpolicy (what Decision 9 used)
    oracle  : the true velocity of every form on 11x11 patches of the *unrotated* view at 9 places
              around the rover (more than the network could compute; only the rotation is missing)

For each we report the test R^2 per form and the fast-simulator score of the rule driven by the predictions.
Writes nothing; prints the table used in docs/DECISIONS.md. Takes ~2 minutes.

usage: python scripts/lookahead_information.py [chromosome .npy = results/best_tuned.npy]
"""
import sys, pickle
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import torch
import controller, esa_problem, fastsim, morphpolicy
from evaluate import ALL_SCENARIOS, scenario_positions
from masks import velocity_matrix

HALF = 16                                              # window +-16 px
OFFSETS = [(dy, dx) for dy in (-12, 0, 12) for dx in (-12, 0, 12)]


def window_means(v, h):
    """mean of v[i, p-h .. p+h] for every form i and pixel p (prefix sums)."""
    k, n = v.shape
    c = np.concatenate([np.zeros((k, 1)), np.cumsum(v, axis=1)], axis=1)
    i = np.arange(n)
    a, b = np.clip(i - h, 0, n - 1), np.clip(i + h + 1, 1, n)
    return (c[:, b] - c[:, a]) / (b - a)


def run_rule(v, length, around, theta):
    """Official rules; the rover asks to morph iff around[current form, p] < theta."""
    best = v.argmax(axis=0)
    pos, mode, cooldown = 0.0, 0, 0
    t_min = length / fastsim.MAX_V
    for step in range(fastsim.MAX_TIME):
        p = min(int(round(pos)), v.shape[1] - 1)
        vel = v[mode, p]
        if cooldown == 0 and around[mode, p] < theta:
            if best[p] != mode:
                cooldown = fastsim.COOLDOWN + 1
            mode = best[p]
        if cooldown > 0:
            cooldown -= 1
        pos += fastsim.MAX_V * vel
        if length - pos <= fastsim.RADIUS:
            return step / t_min
    return (1 + max(length - pos, 0.0) / length) * fastsim.MAX_TIME / t_min


def oracle_features(udp, forms):
    out = []
    for m, s in ALL_SCENARIOS:
        start, goal = scenario_positions(m, s)
        d = goal - start
        length, heading = float(np.linalg.norm(d)), float(np.arctan2(d[1], d[0]))
        rows = []
        for t in range(int(np.ceil(length)) + 1):
            view = udp.env.extract_local_view(torch.Tensor(start + d * min(t / length, 1)), heading, m)[0]
            view = view.numpy() * 255.0                       # back to the height units of mode_view
            patches = []
            for dy, dx in OFFSETS:
                q = view[44 + dy - 5:44 + dy + 6, 44 + dx - 5:44 + dx + 6]
                patches.append(q - q[5, 5] + 1)               # same normalisation as the official mode_view
            rows.append(velocity_matrix(forms, np.array(patches)).reshape(-1))
        out.append(np.array(rows))
    return out


def evaluate_features(name, feats, V, targets):
    n = [min(len(f), v.shape[1]) for f, (v, _) in zip(feats, V)]
    X = np.concatenate([np.c_[f[:k], np.ones(k)] for f, k in zip(feats, n)])
    Y = np.concatenate([t[:, :k].T for t, k in zip(targets, n)])
    track = np.concatenate([[i] * k for i, k in enumerate(n)])
    train = track % 2 == 0
    A = np.linalg.lstsq(X[train], Y[train], rcond=None)[0]
    r2 = [1 - np.var(Y[~train, i] - X[~train] @ A[:, i]) / np.var(Y[~train, i]) for i in range(4)]
    preds = []
    for f, k, (v, _) in zip(feats, n, V):
        p = np.c_[f[:k], np.ones(k)] @ A
        full = np.repeat(p[-1:], v.shape[1], axis=0)
        full[:k] = p
        preds.append(full.T)
    score = min(np.mean([run_rule(v, L, p, th) for (v, L), p in zip(V, preds)])
                for th in np.arange(0.2, 0.81, 0.05))
    print(f"{name:8s} R2 per form {np.round(r2, 2)}   best rule score {score:.4f}", flush=True)


if __name__ == "__main__":
    x = np.load(sys.argv[1] if len(sys.argv) > 1 else "results/best_tuned.npy")
    forms = controller.shape_forms(controller.shape_vector(x))
    udp = esa_problem.load_udp("morphing-rovers")
    tracks = pickle.load(open("results/tracks.pkl", "rb"))
    V = [(velocity_matrix(forms, tr.patches), tr.length) for tr in tracks]
    targets = [window_means(v, HALF) for v, _ in V]
    true = min(np.mean([run_rule(v, L, t, th) for (v, L), t in zip(V, targets)])
               for th in np.arange(0.2, 0.81, 0.05))
    print(f"threshold policy 2.153; rule with the true +-{HALF} px means {true:.4f}")
    y = morphpolicy.random_feature_chromosome(x, seed=1, conv_scale=8.0, smooth=True)
    evaluate_features("random", morphpolicy.feature_tracks(udp, y), V, targets)
    evaluate_features("oracle", oracle_features(udp, forms), V, targets)
