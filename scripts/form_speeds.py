"""Why is the rover not in its fastest form? Counts over the 30 official runs of the submission.

usage: python scripts/form_speeds.py
Reads results/rover_paths.pkl (scripts/rover_paths.py records it, with the speed of all four forms at every
step). Every step driven in a slower form falls in exactly one class:
  locked      a form change happened in the 8 steps before: the cooldown forbids a morph
  morphs now  the rover morphs on this step (the official code computes the speed before the morph, so the
              new form only counts from the next step)
  stays       a morph was allowed, but the network did not ask for one
"""
import pickle
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
from rover_paths import CACHE


def classify(path) -> dict:
    """Steps and lost speed (fastest minus active speed factor) per class for one run."""
    n = len(path.speeds)
    active = path.speeds[np.arange(n), path.mode[:-1]]
    gap = path.speeds.max(axis=1) - active
    slow = ~path.best_steps
    morphs = path.mode[1:] != path.mode[:-1]                     # form change on step v (index v-1)
    locked = path.locked_steps
    classes = {"fastest form": ~slow, "locked": slow & locked,
               "morphs now": slow & ~locked & morphs, "stays": slow & ~locked & ~morphs}
    return {k: (int(m.sum()), float(gap[m].sum())) for k, m in classes.items()}


if __name__ == "__main__":
    with open(CACHE, "rb") as fh:
        paths = pickle.load(fh)
    total = {}
    for p in paths:
        for k, (steps, lost) in classify(p).items():
            s, l = total.get(k, (0, 0.0))
            total[k] = (s + steps, l + lost)
    steps = sum(s for s, _ in total.values())
    lost = sum(l for _, l in total.values())
    print(f"{steps} steps in {len(paths)} runs; speed factor lost to slower forms: {lost:.1f} "
          f"(= {lost / steps:.3f} per step)")
    for k, (s, l) in total.items():
        print(f"  {k:12s} {s:5d} steps ({s / steps:5.1%})   lost {l:7.1f} ({l / lost if lost else 0:5.1%})")
