"""Figure: the same scenarios driven by the solution after different steps of the project.

usage: python scripts/stage_paths.py            record (official simulator, 4 stages x 30 scenarios, ~2 min)
       python scripts/stage_paths.py --plot     only redraw, from results/stage_paths.pkl

Top row: the routes on the terrain; bottom row: distance to the sample against the step. The routes of the
stages are almost the same (all of them steer towards the sample), the difference is how fast the rover
moves along them: that is what the forms and the switching rule change. Writes docs/img/stage_paths.png.
"""
import pickle
import sys
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from heldout_study import stages
from rover_paths import crop
import trajectories

CACHE = "results/stage_paths.pkl"
OUT = "docs/img/stage_paths.png"
STAGES = [0, 1, 3, 7]                                  # indices into heldout_study.stages()
LABELS = ["all-ones forms", "k-means forms", "GA (fast simulator)", "submitted"]
# ordered steps: grey for the starting point, then one blue hue from light to dark
COLOURS = ["#9aa0a6", "#8db7ec", "#3a7bd5", "#0b2f6b"]
WIDTHS = [1.4, 1.4, 1.6, 2.2]
SHOWN = [(2, 1), (4, 3), (4, 4)]                       # (map, scenario), 0-based: 3/2, 5/4, 5/5


def record() -> dict:
    """{label: list of 30 RoverPath} for the chosen stages, cached in CACHE."""
    st = stages()
    out = {LABELS[k]: trajectories.record_all(st[i][1]) for k, i in enumerate(STAGES)}
    with open(CACHE, "wb") as fh:
        pickle.dump(out, fh)
    return out


def distance(path) -> np.ndarray:
    """Distance (px) from the rover to the sample at every step."""
    return np.linalg.norm(path.xy - path.goal[None], axis=1)


def plot(runs: dict, out: str = OUT) -> None:
    fig, axes = plt.subplots(2, len(SHOWN), figsize=(4.2 * len(SHOWN), 8.2),
                             gridspec_kw={"height_ratios": [1.15, 1]})
    for col, (m, s) in enumerate(SHOWN):
        i = 5 * m + s
        sub = runs[LABELS[-1]][i]
        ax = axes[0, col]
        x0, x1, y0, y1 = crop(sub)
        terrain = trajectories.heightmap(m)
        ax.imshow(terrain[y0:y1, x0:x1], cmap="gray", origin="lower", extent=(x0, x1, y0, y1))
        for label, c, w in zip(LABELS, COLOURS, WIDTHS):
            p = runs[label][i]
            ax.plot(p.xy[:, 0], p.xy[:, 1], color=c, lw=w)
        ax.plot(*sub.start, "o", ms=8, mfc="white", mec="black")
        ax.plot(*sub.goal, "*", ms=14, mfc="white", mec="black")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"map {m + 1}, scenario {s + 1}", fontsize=11)

        ax = axes[1, col]
        for label, c, w in zip(LABELS, COLOURS, WIDTHS):
            p = runs[label][i]
            d = distance(p)
            ax.plot(np.arange(len(d)), d, color=c, lw=w,
                    label=f"{label}: {p.score:.2f}, {p.outcome}" + (f" at {len(d) - 1}" if p.reached else ""))
        ax.axvline(trajectories.MAX_STEPS, color="#5f6368", lw=0.8, ls=":")
        ax.set_xlim(0, trajectories.MAX_STEPS + 10)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("step")
        if col == 0:
            ax.set_ylabel("distance to the sample (px)")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False, loc="upper right", title="stage: score, end", title_fontsize=7.5)
    fig.suptitle("The same scenarios after different steps: almost the same route, very different speed",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    if "--plot" in sys.argv:
        with open(CACHE, "rb") as fh:
            runs = pickle.load(fh)
    else:
        runs = record()
        for label in LABELS:
            print(f"{label:22s} mean score {np.mean([p.score for p in runs[label]]):.6f}")
    plot(runs)
