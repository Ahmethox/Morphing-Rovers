"""Figure: the paths of the submitted rover in all 30 scenarios, coloured by the active form.

usage: python scripts/rover_paths.py            record the paths (official simulator, ~30 s) and draw the figure
       python scripts/rover_paths.py --plot     only redraw, from results/rover_paths.pkl

Writes results/rover_paths.pkl (the recorded paths, also used by scripts/rover_animation.py) and
docs/img/rover_paths.png.
"""
import pickle
import sys
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import trajectories

CACHE = "results/rover_paths.pkl"
OUT = "docs/img/rover_paths.png"
# one colour per form (first four slots of a colour-blind-checked categorical palette)
FORM_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARGIN = 80          # pixels of terrain shown around the path


def load_or_record(record: bool = True) -> list:
    """The 30 recorded paths of the submission: recorded now (and cached) or read from the cache."""
    if record:
        paths = trajectories.record_all(trajectories.load_submission())
        with open(CACHE, "wb") as fh:
            pickle.dump(paths, fh)
        return paths
    with open(CACHE, "rb") as fh:
        return pickle.load(fh)


def crop(path) -> tuple[int, int, int, int]:
    """Square window (x0, x1, y0, y1) around the path and the sample, clipped to the map."""
    pts = np.vstack([path.xy, path.goal[None]])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    centre, half = (lo + hi) / 2, (hi - lo).max() / 2 + MARGIN
    x0, y0 = np.maximum(centre - half, 0).astype(int)
    return x0, int(centre[0] + half), y0, int(centre[1] + half)


def segments(path) -> LineCollection:
    """The path as line pieces, each piece coloured by the form the rover had while driving it."""
    pieces = np.stack([path.xy[:-1], path.xy[1:]], axis=1)
    colours = [FORM_COLOURS[m] for m in path.mode[1:]]
    return LineCollection(pieces, colors=colours, linewidths=1.6, capstyle="round")


def draw_panel(ax, path, terrain) -> None:
    x0, x1, y0, y1 = crop(path)
    ax.imshow(terrain[y0:y1, x0:x1], cmap="gray", origin="lower", extent=(x0, x1, y0, y1), alpha=0.75)
    ax.add_collection(segments(path))
    ax.plot(*path.start, "o", ms=6, mfc="white", mec="black", mew=1.2, zorder=3)
    ax.plot(*path.goal, "*", ms=11, mfc="white" if path.reached else "black", mec="black", mew=1.0, zorder=3)
    if not path.reached:
        ax.plot(*path.xy[-1], "X", ms=7, mfc="black", mec="white", mew=0.8, zorder=4)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_xticks([]); ax.set_yticks([])
    state = "reached" if path.reached else "missed"
    ax.set_title(f"map {path.map_id + 1} · sc {path.scenario_id + 1}: {path.score:.2f} ({state})", fontsize=8.5)


def plot(paths: list) -> None:
    fig, axes = plt.subplots(6, 5, figsize=(13, 16.5))
    terrains = {}
    for p in paths:
        if p.map_id not in terrains:
            terrains[p.map_id] = trajectories.heightmap(p.map_id)
        draw_panel(axes[p.map_id, p.scenario_id], p, terrains[p.map_id])
    handles = [Line2D([], [], color=c, lw=2.5, label=f"form {i + 1}") for i, c in enumerate(FORM_COLOURS)]
    handles += [Line2D([], [], ls="", marker="o", mfc="white", mec="black", label="landing site"),
                Line2D([], [], ls="", marker="*", ms=11, mfc="white", mec="black", label="sample (reached)"),
                Line2D([], [], ls="", marker="*", ms=11, mfc="black", mec="black", label="sample (missed)"),
                Line2D([], [], ls="", marker="X", mfc="black", mec="white", label="where a missed run ended")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
    mean = np.mean([p.score for p in paths])
    fig.suptitle(f"Submitted rover in all 30 scenarios (official simulator): fitness {mean:.4f}, "
                 f"{sum(p.reached for p in paths)}/30 samples reached", fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    fig.savefig(OUT, dpi=110)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    paths = load_or_record(record="--plot" not in sys.argv)
    print(f"fitness {np.mean([p.score for p in paths]):.6f}, reached {sum(p.reached for p in paths)}/30, "
          f"form switches per run {np.mean([p.switches for p in paths]):.1f}")
    plot(paths)
