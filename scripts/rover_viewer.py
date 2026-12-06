"""Interactive page (one offline HTML file) to replay the submitted rover in any of the 30 scenarios, and in
NEW_PER_MAP new scenarios per map that were never used for tuning (the held-out set of Decision 20). For
comparison every scenario also carries the run of the starting solution (controller with all-ones forms, the
first row of the progress table), shown as a grey "ghost" rover when the box on the page is ticked.

usage: python scripts/rover_viewer.py
Reads results/rover_paths.pkl (written by scripts/rover_paths.py) and writes docs/viewer/rover_viewer.html.
Open the file in a browser: pick a scenario, press Play or drag the slider. Everything (paths, terrain
pictures, the four forms) is embedded in the file, so it works without internet and without Python.
"""
import base64
import io
import json
import pickle
from pathlib import Path
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import controller
import layout
import trajectories
from rover_paths import CACHE, FORM_COLOURS, crop

OUT = Path("docs/viewer/rover_viewer.html")
NEW_PER_MAP = 2           # held-out scenarios shown per map: the first ones of heldout.random_scenarios(10, 2026, "official")
IMAGE_SIZE = 520          # terrain pictures are scaled to this many pixels per side (keeps the file small)


def png_data_url(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=60, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def terrain_picture(terrain, box) -> str:
    """Grey JPEG of the terrain inside the crop box, north up, as a data URL."""
    x0, x1, y0, y1 = box
    patch = terrain[y0:y1, x0:x1][::-1]                       # image rows go downwards
    lo, hi = float(patch.min()), float(patch.max())
    grey = ((patch - lo) / max(hi - lo, 1e-9) * 200 + 40).astype(np.uint8)
    img = Image.fromarray(grey).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def form_pictures(forms) -> list[str]:
    """The four 11 x 11 masks drawn with the same colour map as the animation."""
    out = []
    for f in forms:
        fig, ax = plt.subplots(figsize=(1.6, 1.6))
        ax.imshow(f, cmap="terrain"); ax.axis("off")
        out.append(png_data_url(fig))
    return out


def square_box(path, height: int, width: int) -> tuple[int, int, int, int]:
    """Square window around the path (same size as rover_paths.crop), shifted, not cut, to stay on the map."""
    x0, x1, y0, y1 = crop(path)
    pts = np.vstack([path.xy, path.goal[None]])
    size = int(min(max(x1 - x0, y1 - y0, 2 * 80), height, width))
    cx, cy = (pts.min(axis=0) + pts.max(axis=0)) / 2
    x0 = int(np.clip(cx - size / 2, 0, width - size))
    y0 = int(np.clip(cy - size / 2, 0, height - size))
    return x0, x0 + size, y0, y0 + size


def ghost_data(path) -> dict:
    """The comparison run: only positions (0.1 px), how it ended and its score."""
    return {"xy": np.round(path.xy, 1).tolist(), "outcome": path.outcome, "score": round(path.score, 4)}


def scenario_data(path, terrain, name=None, ghost=None) -> dict:
    """Everything the page needs for one scenario (coordinates rounded to 0.01 px). A held-out path
    (scenario_id = -1) is put in the group "new". The window holds the ghost path too."""
    both = path if ghost is None else trajectories.RoverPath(
        path.map_id, path.scenario_id, np.vstack([path.xy, ghost.xy]), path.mode, path.efficiency,
        path.start, path.goal, path.d, path.t)
    box = square_box(both, *terrain.shape)
    return {"name": name or f"map {path.map_id + 1} · scenario {path.scenario_id + 1}",
            "group": "official" if path.scenario_id >= 0 else "new",
            "outcome": path.outcome, "score": round(path.score, 4), "box": box,
            "xy": np.round(path.xy, 2).tolist(), "mode": path.mode.tolist(),
            "eff": np.round(path.efficiency, 3).tolist(),
            "speeds": None if path.speeds is None else np.round(path.speeds, 2).tolist(),
            "best": None if path.speeds is None else path.best_steps.astype(int).tolist(),   # exact, not rounded
            "start": np.round(path.start, 2).tolist(), "goal": np.round(path.goal, 2).tolist(),
            "image": terrain_picture(terrain, box),
            "ghost": None if ghost is None else ghost_data(ghost)}


def new_paths(x, per_map: int = NEW_PER_MAP) -> list:
    """Recorded runs of x on the first per_map held-out scenarios of every map (official simulator)."""
    import heldout
    chosen, count = [], {}
    for m, start, goal in heldout.random_scenarios(10, 2026, "official"):
        if count.get(m, 0) < per_map:
            count[m] = count.get(m, 0) + 1
            chosen.append(trajectories.record_new(x, m, start, goal))
    return chosen


def build(paths, forms, extra=(), ghosts=None) -> str:
    """The page for the official paths (their mean is the fitness shown) plus the held-out paths in extra;
    ghosts (optional) = the comparison runs, in the same order as paths + extra."""
    terrains = {}
    scenarios = []
    number = {}
    everything = list(paths) + list(extra)
    ghosts = [None] * len(everything) if ghosts is None else list(ghosts)
    for p, g in zip(everything, ghosts):
        if p.map_id not in terrains:
            terrains[p.map_id] = trajectories.heightmap(p.map_id)
        name = None
        if p.scenario_id < 0:
            number[p.map_id] = number.get(p.map_id, 0) + 1
            name = f"map {p.map_id + 1} · new {number[p.map_id]}"
        scenarios.append(scenario_data(p, terrains[p.map_id], name, g))
    data = {"scenarios": scenarios, "forms": form_pictures(forms), "colours": FORM_COLOURS,
            "fitness": round(float(np.mean([p.score for p in paths])), 6)}
    template = (Path(__file__).parent / "rover_viewer_template.html").read_text(encoding="utf-8")
    return template.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    with open(CACHE, "rb") as fh:
        paths = pickle.load(fh)
    x = trajectories.load_submission()
    start = controller.steering_chromosome()                    # the starting solution: all-ones forms
    ghosts = trajectories.record_all(start) + new_paths(start)
    html = build(paths, layout.masks(x), new_paths(x), ghosts)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
