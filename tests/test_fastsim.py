"""The fast 1-D simulator must follow the official rules on hand-made tracks."""

import numpy as np

import fastsim


def test_full_speed_on_a_straight_track_matches_the_formula():
    length = 110.0
    v = np.ones((4, 111))                          # every form always at full speed
    # the rover covers 11 px per step and stops within 6 px of the target: after step k it is at 11(k+1)
    steps = next(k for k in range(500) if length - 11 * (k + 1) <= 6)
    assert fastsim.run_track(v, length) == steps / (length / 11)


def test_rover_that_never_moves_gets_the_worst_score():
    v = np.zeros((4, 200))
    v[:, 0] = 0.0
    score = fastsim.run_track(v, 199.0)
    assert score == (1 + 1.0) * 500 / (199.0 / 11)


def test_morphing_to_a_faster_form_helps_and_threshold_can_block_it():
    v = np.full((4, 400), 0.3)
    v[2, 100:] = 0.9            # form 2 becomes better after pixel 100. At step 0 the previous efficiency
                                # is 0 (official rule), so the rover always asks to morph once at the start;
                                # there all forms are equal and it keeps form 0.
    greedy = fastsim.run_track(v, 399.0, theta=1.0)
    never = fastsim.run_track(v, 399.0, theta=0.2)  # 0.3 > theta: the rover never asks to morph
    assert greedy < never
