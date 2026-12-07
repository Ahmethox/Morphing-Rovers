"""Figures for the report: the four forms and the routes of scenario 1 of every map -> docs/img/forms.png, trajectories.png.

usage: python scripts/figures.py <chromosome .npy>
"""
import sys, json, importlib
from pathlib import Path
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import esa_problem, layout
from rover_paths import FORM_COLOURS   # the form colours of all rover pictures

OUT = Path("docs/img")
udp = esa_problem.load_udp("morphing-rovers")
off = importlib.import_module("official.morphing-rovers")
x = np.load(sys.argv[1])

# 1. the four forms
forms = layout.masks(x)
fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
for i, ax in enumerate(axes):
    im = ax.imshow(forms[i], cmap="terrain")
    ax.set_title(f"form {i + 1}", color=FORM_COLOURS[i]); ax.axis("off"); fig.colorbar(im, ax=ax, shrink=0.8)
fig.suptitle("Rover forms (11x11 terrain masks) of the best solution")
fig.tight_layout(); fig.savefig(OUT / "forms.png", dpi=120); plt.close(fig)

# 2. trajectories (scenario 1 of every map) with the Dijkstra plan
plans = {(p["map"], p["scenario"]): p for p in json.load(open("results/plans.json"))}
fig, axes = plt.subplots(2, 3, figsize=(13, 9))
for m, ax in enumerate(axes.flat):
    rover = off.Rover(x)
    start = off.SCENARIO_POSITIONS[m][0][:2].clone(); goal = off.SCENARIO_POSITIONS[m][0][2:4]
    rover.reset(start.clone()); d0 = float((goal - start).norm())   # the official code moves the
    xs, ys, modes = [float(start[0])], [float(start[1])], [0]  # position tensor in place
    for t in range(500):
        rv, mv = udp.env.extract_local_view(rover.position, rover.angle, m)
        rover.update_rover_state(rv, mv, goal - rover.position, d0)
        xs.append(float(rover.position[0])); ys.append(float(rover.position[1])); modes.append(rover.current_mode)
        if float((goal - rover.position).norm()) <= 6: break
    hmap = udp.env.heightmaps[m].numpy(); H = hmap.shape[0]
    pad = 150
    x0, x1 = int(min(xs + [float(goal[0])]) - pad), int(max(xs + [float(goal[0])]) + pad)
    y0, y1 = int(min(ys + [float(goal[1])]) - pad), int(max(ys + [float(goal[1])]) + pad)
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, hmap.shape[1]), min(y1, H)
    # map row = H - y (official convention)
    ax.imshow(hmap, cmap="gray", extent=(0, hmap.shape[1], 0, H), origin="upper")
    path = np.array(plans[(m, 0)]["path"])
    ax.plot(path[:, 0], path[:, 1], "--", color="#7b3fc4", lw=1.5, label="Dijkstra plan")
    ax.scatter(xs, ys, c=[FORM_COLOURS[f] for f in modes], s=6, label="rover (colour = form)")
    ax.plot(*start.numpy(), "go", ms=8, label="landing site"); ax.plot(*goal.numpy(), "r*", ms=14, label="sample")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_title(f"map {m+1}, scenario 1: {t+1} steps (T_min {d0/11:.0f})")
axes.flat[0].legend(fontsize=7, loc="best")
fig.tight_layout(); fig.savefig(OUT / "trajectories.png", dpi=110); plt.close(fig)
print("written: forms.png, trajectories.png in", OUT)
