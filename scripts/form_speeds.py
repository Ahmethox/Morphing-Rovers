"""Why is the rover not in its fastest form? Counts over the 30 official runs of the submission.

usage: python scripts/form_speeds.py
Reads results/rover_paths.pkl (scripts/rover_paths.py records it, with the speed of all four forms at every
step). Every step driven in a slower form falls in exactly one class:
  locked      a form change happened in the 8 steps before: the cooldown forbids a morph
  morphs now  the rover morphs on this step (the official code computes the speed before the morph, so the
              new form only counts from the next step)
  stays       a morph was allowed, but the network did not ask for one
Second part: was each morph worth it? For a change from form a to form b, the gain is the sum of
(speed of b - speed of a) over the steps the rover then stays in b. Approximation: the positions are those
of the real run (without the morph the rover would be slightly elsewhere).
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


def morph_gains(path) -> np.ndarray:
    """Gain (sum of speed factor differences, new form minus old form) of every form change of the run,
    over the steps until the next change or the end of the run."""
    changes = np.flatnonzero(path.mode[1:] != path.mode[:-1]) + 1     # new form after step u
    ends = np.r_[changes[1:], len(path.speeds)]
    gains = []
    for u, end in zip(changes, ends):
        old, new = path.mode[u - 1], path.mode[u]
        steps = np.arange(u, end)                                   # steps u+1 .. end (index = step - 1)
        gains.append(float(np.sum(path.speeds[steps, new] - path.speeds[steps, old])))
    return np.array(gains)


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
    gains = np.concatenate([morph_gains(p) for p in paths])
    good, bad = gains > 0, gains < 0                             # (a change on the last step has gain 0)
    print(f"{len(gains)} form changes: {good.mean():.1%} paid off over the time spent in the new form, "
          f"{bad.mean():.1%} did not")
    print(f"  gained by the good ones {gains[good].sum():.1f}, lost by the bad ones {-gains[bad].sum():.1f} "
          f"(= {-gains[bad].sum() / steps:.3f} speed factor per step)")
