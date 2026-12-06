"""Figure: the six official maps whole, with their 30 scenarios and the routes of the submitted rover.

usage: python scripts/maps_overview.py
Reads results/rover_paths.pkl (written by scripts/rover_paths.py) and writes docs/img/maps.png.
Per map: the height map (bright = high), the area the official code allows (dashed: MIN_BORDER_DISTANCE from
the edge; a rover outside it is stopped), and per scenario the landing site, the sample and the route.
"""
import pickle
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import evaluate
import trajectories
from rover_paths import CACHE

OUT = "docs/img/maps.png"
ROUTE = "#257de0"          # reached
MISSED = "#f47230"         # sample not reached


def draw_map(ax, m: int, paths: list, border: int) -> None:
    terrain = trajectories.heightmap(m)
    height, width = terrain.shape
    ax.imshow(terrain, cmap="gray", origin="lower", extent=(0, width, 0, height))
    ax.add_patch(Rectangle((border, border), width - 2 * border, height - 2 * border,
                           fill=False, ec="white", lw=0.8, ls=(0, (4, 3))))
    for p in paths:
        colour = ROUTE if p.reached else MISSED
        ax.plot(p.xy[:, 0], p.xy[:, 1], color="black", lw=3.2, alpha=0.5, solid_capstyle="round")
        ax.plot(p.xy[:, 0], p.xy[:, 1], color=colour, lw=1.8, solid_capstyle="round")
        ax.plot(*p.start, "o", ms=6, mfc="white", mec="black", mew=1.0, zorder=3)
        ax.plot(*p.goal, "*", ms=11, mfc="white" if p.reached else MISSED, mec="black", mew=0.8, zorder=3)
        ax.annotate(str(p.scenario_id + 1), p.start, xytext=(5, 5), textcoords="offset points", fontsize=8.5,
                    color="black", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(0, width); ax.set_ylim(0, height)
    ax.set_xticks([]); ax.set_yticks([])
    reached = sum(p.reached for p in paths)
    ax.set_title(f"map {m + 1} ({width}×{height} px): {reached}/5 reached, "
                 f"mean {np.mean([p.score for p in paths]):.2f}", fontsize=10)


def plot(paths: list) -> None:
    _, official = evaluate._load()
    fig, axes = plt.subplots(2, 3, figsize=(13, 9.6))
    for m, ax in enumerate(axes.flat):
        draw_map(ax, m, [p for p in paths if p.map_id == m], official.MIN_BORDER_DISTANCE)
    handles = [Line2D([], [], color=ROUTE, lw=2, label="route, sample reached"),
               Line2D([], [], color=MISSED, lw=2, label="route, sample missed"),
               Line2D([], [], ls="", marker="o", mfc="white", mec="black", label="landing site (scenario number)"),
               Line2D([], [], ls="", marker="*", ms=11, mfc="white", mec="black", label="sample"),
               Line2D([], [], color="#5f6368", lw=1, ls=(0, (4, 3)), label="allowed area")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9.5)
    fig.suptitle(f"The six official maps and their 30 scenarios, with the routes of the submitted rover "
                 f"(fitness {np.mean([p.score for p in paths]):.4f})", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(OUT, dpi=100)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    with open(CACHE, "rb") as fh:
        plot(pickle.load(fh))
