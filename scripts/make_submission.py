"""Pick the best chromosome among candidates, verify it with the official udp.fitness, write the submission.

usage: python scripts/make_submission.py <candidate .npy> [<candidate .npy> ...]
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import numpy as np
import esa_problem, layout
from vsi.esa import write_submission

if __name__ == "__main__":
    udp = esa_problem.load_udp("morphing-rovers")
    lower, upper = map(np.array, udp.get_bounds())
    scored = []
    for path in sys.argv[1:]:
        x = np.load(path)
        assert len(x) == 19133 and np.all(lower <= x) and np.all(x <= upper), f"{path}: outside the bounds"
        f = udp.fitness(x)[0]
        print(f"{path}: udp.fitness = {f:.6f}")
        scored.append((f, path, x))
    f, path, x = min(scored, key=lambda t: t[0])
    clean = [float(v) for v in x]
    start = layout.INDEX["hyper"][0]
    clean[start:] = [int(round(v)) for v in clean[start:]]          # integer genes as ints
    out = "submission/morphing-rovers.json"
    Path("submission").mkdir(exist_ok=True)
    write_submission("spoc-2-morphing-rovers", "morphing-rovers", clean, out)
    again = udp.fitness(np.array(json.load(open(out))[0]["decisionVector"], dtype=float))[0]
    print(f"best: {path} -> {out}; fitness re-read from the JSON file: {again:.6f}")
