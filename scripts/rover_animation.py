"""Animation (GIF) of the submitted rover driving one scenario of the official simulator.

usage: python scripts/rover_animation.py [map scenario]      (1-based, default: map 3, scenario 2)

Left: the terrain around the route; the path is drawn step by step in the colour of the active form.
Top right: the four forms (11 x 11 masks of the chromosome); the active one has a frame in its colour.
Bottom right: the speed factor of the active form on the terrain below the rover (1 = full speed).

Reads results/rover_paths.pkl when scripts/rover_paths.py has written it (else records the scenario, a few
seconds); writes docs/img/rover_animation_map<m>_sc<s>.gif.
"""
import os
import pickle
import sys
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
import layout
import trajectories
from rover_paths import CACHE, FORM_COLOURS, crop

STEPS_PER_FRAME = 2      # draw every second simulator step: half the frames, same motion
FPS = 15
HOLD = 20                # extra frames showing the end result


def get_path(x, map_id: int, scenario_id: int):
    """The recorded path from the cache of rover_paths.py, or a fresh official recording."""
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as fh:
            for p in pickle.load(fh):
                if (p.map_id, p.scenario_id) == (map_id, scenario_id):
                    return p
    return trajectories.record(x, map_id, scenario_id)


def frame_steps(n: int) -> list[int]:
    """Which path index each frame shows: every STEPS_PER_FRAME-th step, the last step, then a pause."""
    steps = list(range(0, n, STEPS_PER_FRAME))
    if steps[-1] != n - 1:
        steps.append(n - 1)
    return steps + [n - 1] * HOLD


def animate(path, forms, out: str) -> None:
    fig = plt.figure(figsize=(10, 5.4))
    grid = fig.add_gridspec(4, 4, width_ratios=[1.4, 1.4, 1, 1], hspace=0.6, wspace=0.2,
                            left=0.02, right=0.98, bottom=0.1, top=0.9)
    ax_map = fig.add_subplot(grid[:, :2])
    ax_forms = [fig.add_subplot(grid[i // 2, 2 + i % 2]) for i in range(4)]
    ax_speed = fig.add_subplot(grid[2:, 2:])

    # map with landing site and sample
    x0, x1, y0, y1 = crop(path)
    terrain = trajectories.heightmap(path.map_id)
    ax_map.imshow(terrain[y0:y1, x0:x1], cmap="gray", origin="lower", extent=(x0, x1, y0, y1), alpha=0.75)
    ax_map.plot(*path.start, "o", ms=8, mfc="white", mec="black", mew=1.2, zorder=3)
    ax_map.plot(*path.goal, "*", ms=15, mfc="white", mec="black", mew=1.0, zorder=3)
    ax_map.set_xlim(x0, x1); ax_map.set_ylim(y0, y1)
    ax_map.set_xticks([]); ax_map.set_yticks([])
    trail = LineCollection([], linewidths=2.5, capstyle="round")
    ax_map.add_collection(trail)
    rover, = ax_map.plot([], [], "o", ms=11, mec="black", mew=1.5, zorder=4)

    # the four forms
    frames_of_forms = []
    for i, ax in enumerate(ax_forms):
        ax.imshow(forms[i], cmap="terrain")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"form {i + 1}", fontsize=10)
        frames_of_forms.append(ax.spines.values())

    # speed factor over time
    n = len(path.xy)
    ax_speed.set_xlim(0, n); ax_speed.set_ylim(0, 1.05)
    ax_speed.set_xlabel("time step"); ax_speed.set_title("speed factor of the active form", fontsize=10)
    ax_speed.grid(alpha=0.3)
    speed = ax_speed.scatter([], [], s=6)
    title = fig.suptitle("", fontsize=12)

    pieces = np.stack([path.xy[:-1], path.xy[1:]], axis=1)
    colours = np.array([FORM_COLOURS[m] for m in path.mode])

    def update(k):
        mode = path.mode[k]
        trail.set_segments(pieces[:k]); trail.set_colors(colours[1:k + 1])
        rover.set_data([path.xy[k, 0]], [path.xy[k, 1]]); rover.set_markerfacecolor(FORM_COLOURS[mode])
        for i, spines in enumerate(frames_of_forms):
            for sp in spines:
                sp.set_edgecolor(FORM_COLOURS[i] if i == mode else "#bbbbbb")
                sp.set_linewidth(4 if i == mode else 1)
        speed.set_offsets(np.column_stack([np.arange(k + 1), path.efficiency[:k + 1]]))
        speed.set_color(colours[:k + 1])
        switches = int(np.count_nonzero(np.diff(path.mode[:k + 1])))
        end = ""
        if k == n - 1:
            end = f" — {path.outcome}, score {path.score:.2f}"
        title.set_text(f"Map {path.map_id + 1}, scenario {path.scenario_id + 1}: step {k}, form {mode + 1}, "
                       f"{switches} form changes{end}")
        return trail, rover, speed, title

    anim = FuncAnimation(fig, update, frames=frame_steps(n), blit=False)
    anim.save(out, writer=PillowWriter(fps=FPS), dpi=72)
    plt.close(fig)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB, {len(frame_steps(n))} frames)")


if __name__ == "__main__":
    m, s = (int(a) for a in sys.argv[1:3]) if len(sys.argv) >= 3 else (3, 2)
    x = trajectories.load_submission()
    path = get_path(x, m - 1, s - 1)
    animate(path, layout.masks(x), f"docs/img/rover_animation_map{m}_sc{s}.gif")
