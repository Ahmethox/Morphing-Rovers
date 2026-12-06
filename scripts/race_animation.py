"""Animation (GIF): the submitted rover and the starting solution driving the same scenario at the same time.

usage: python scripts/race_animation.py [map scenario]       (1-based, default: map 3, scenario 2)

The starting solution is the first row of the progress table: the same steering controller with all four
forms set to ones (fitness 2.685). Left: both rovers on the terrain (submitted: path in the colour of its
active form; starting solution: dark grey, dashed). Right: distance to the sample against the time step.
Reads results/stage_paths.pkl (written by scripts/stage_paths.py); writes docs/img/race_map<m>_sc<s>.gif.
"""
import os
import pickle
import sys
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from PIL import Image
import trajectories
from rover_animation import FPS, HOLD, STEPS_PER_FRAME
from rover_paths import FORM_COLOURS, crop
from stage_paths import CACHE, LABELS, distance

GHOST = "#2b2e33"
FIXED = FORM_COLOURS + [GHOST, "#ffffff", "#000000"]     # colours that must stay exact in the GIF palette


def shared_palette(frame: Image.Image) -> Image.Image:
    """One palette for every frame: 256 - len(FIXED) colours of the (final) frame + the FIXED colours.
    With a palette per frame (the default) the terrain changes colour slightly in every frame, so the GIF
    cannot store only the changed pixels: 5.5 MB instead of about 0.4 MB."""
    base = frame.quantize(colors=256 - len(FIXED), method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    values = base.getpalette()[:3 * (256 - len(FIXED))]
    for c in FIXED:
        values += [round(255 * v) for v in to_rgb(c)]
    pal = Image.new("P", (1, 1))
    pal.putpalette(values)
    return pal


def save_gif(frames: list, out: str) -> None:
    """RGB frames -> GIF with one shared palette and no dithering."""
    pal = shared_palette(frames[-1])
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(out, save_all=True, append_images=q[1:], duration=round(1000 / FPS), loop=0, optimize=True)


def race_frames(n_fast: int, n_slow: int) -> list[int]:
    """Time step shown by each frame: every STEPS_PER_FRAME-th step up to the end of the longer run, a pause."""
    n = max(n_fast, n_slow)
    steps = list(range(0, n, STEPS_PER_FRAME))
    if steps[-1] != n - 1:
        steps.append(n - 1)
    return steps + [n - 1] * HOLD


def animate(fast, slow, out: str) -> None:
    """fast = the submitted run, slow = the starting solution, same scenario."""
    fig, (ax_map, ax_d) = plt.subplots(1, 2, figsize=(10, 5), gridspec_kw={"width_ratios": [1, 1.1]})
    both = trajectories.RoverPath(fast.map_id, fast.scenario_id, np.vstack([fast.xy, slow.xy]), fast.mode,
                                  fast.efficiency, fast.start, fast.goal, fast.d, fast.t)
    x0, x1, y0, y1 = crop(both)
    terrain = trajectories.heightmap(fast.map_id)
    ax_map.imshow(terrain[y0:y1, x0:x1], cmap="gray", origin="lower", extent=(x0, x1, y0, y1), alpha=0.75)
    ax_map.plot(*fast.start, "o", ms=8, mfc="white", mec="black", mew=1.2, zorder=3)
    ax_map.plot(*fast.goal, "*", ms=15, mfc="white", mec="black", mew=1.0, zorder=3)
    ax_map.set_xlim(x0, x1); ax_map.set_ylim(y0, y1)
    ax_map.set_xticks([]); ax_map.set_yticks([])
    slow_line, = ax_map.plot([], [], color=GHOST, lw=2, ls=(0, (4, 3)))
    trail = LineCollection([], linewidths=2.5, capstyle="round")
    ax_map.add_collection(trail)
    slow_dot, = ax_map.plot([], [], "o", ms=11, mfc=GHOST, mec="white", mew=0.8, zorder=4)
    fast_dot, = ax_map.plot([], [], "o", ms=11, mec="black", mew=1.5, zorder=5)

    d_fast, d_slow = distance(fast), distance(slow)
    n = max(len(d_fast), len(d_slow))
    ax_d.set_xlim(0, n + 5); ax_d.set_ylim(0, 1.05 * max(d_fast.max(), d_slow.max()))
    ax_d.set_xlabel("time step"); ax_d.set_ylabel("distance to the sample (px)")
    ax_d.grid(alpha=0.3); ax_d.spines[["top", "right"]].set_visible(False)
    line_fast, = ax_d.plot([], [], color=FORM_COLOURS[0], lw=2.2, label=f"submitted ({fast.score:.2f})")
    line_slow, = ax_d.plot([], [], color=GHOST, lw=1.8, ls=(0, (4, 3)),
                           label=f"starting solution, all-ones forms ({slow.score:.2f})")
    ax_d.legend(frameon=False, fontsize=9, loc="upper right")
    title = fig.suptitle("", fontsize=12)

    pieces = np.stack([fast.xy[:-1], fast.xy[1:]], axis=1)
    colours = np.array([FORM_COLOURS[m] for m in fast.mode])

    def update(k):
        kf, ks = min(k, len(d_fast) - 1), min(k, len(d_slow) - 1)
        trail.set_segments(pieces[:kf]); trail.set_colors(colours[1:kf + 1])
        fast_dot.set_data([fast.xy[kf, 0]], [fast.xy[kf, 1]]); fast_dot.set_markerfacecolor(FORM_COLOURS[fast.mode[kf]])
        slow_line.set_data(slow.xy[:ks + 1, 0], slow.xy[:ks + 1, 1])
        slow_dot.set_data([slow.xy[ks, 0]], [slow.xy[ks, 1]])
        line_fast.set_data(np.arange(kf + 1), d_fast[:kf + 1])
        line_slow.set_data(np.arange(ks + 1), d_slow[:ks + 1])
        state = []
        for name, path, kk in (("submitted", fast, kf), ("start", slow, ks)):
            ended = kk == len(path.xy) - 1
            state.append(f"{name}: {path.outcome} at {kk}" if ended else f"{name}: {distance(path)[kk]:.0f} px to go")
        title.set_text(f"Map {fast.map_id + 1}, scenario {fast.scenario_id + 1}, step {k} — " + " · ".join(state))
        return trail, fast_dot, slow_line, slow_dot, line_fast, line_slow, title

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.set_dpi(72)
    frames = []
    for k in race_frames(len(d_fast), len(d_slow)):
        update(k)
        fig.canvas.draw()
        frames.append(Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB"))
    plt.close(fig)
    save_gif(frames, out)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.2f} MB, {len(frames)} frames)")


if __name__ == "__main__":
    m, s = (int(a) for a in sys.argv[1:3]) if len(sys.argv) >= 3 else (3, 2)
    with open(CACHE, "rb") as fh:
        runs = pickle.load(fh)
    i = 5 * (m - 1) + (s - 1)
    animate(runs[LABELS[-1]][i], runs[LABELS[0]][i], f"docs/img/race_map{m}_sc{s}.gif")
