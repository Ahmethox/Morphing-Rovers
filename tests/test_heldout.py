"""Held-out scenarios run the unchanged official simulator and leave its scenario table untouched."""

import importlib

import numpy as np
import pytest

import evaluate
import heldout
import trajectories


@pytest.fixture(scope="module")
def official():
    evaluate._load()
    return importlib.import_module("official.morphing-rovers")


def test_an_official_scenario_gives_the_official_score(official):
    x = trajectories.load_submission()
    start, goal = evaluate.scenario_positions(5, 3)
    assert heldout.score(x, 5, start, goal) == pytest.approx(evaluate.scenario_score(x, 5, 3), abs=1e-9)


def test_a_new_scenario_changes_the_score_and_the_table_is_restored(official):
    before = heldout.scenario_table().clone()
    x = trajectories.load_submission()
    new = heldout.score(x, 2, np.array([600.0, 700.0]), np.array([900.0, 800.0]))
    assert all(new != evaluate.scenario_score(x, 2, s) for s in range(5))      # really a different scenario
    assert heldout.scenario_table().equal(before)


def test_random_scenarios_are_reproducible_and_inside_the_allowed_area():
    a, b = heldout.random_scenarios(4, seed=5), heldout.random_scenarios(4, seed=5)
    assert len(a) == 24 and [m for m, _, _ in a] == sorted(m for m, _, _ in a)
    for (m, s, g), (m2, s2, g2) in zip(a, b):
        assert m == m2 and np.array_equal(s, s2) and np.array_equal(g, g2)
        x0, x1, y0, y1 = heldout.allowed_box(m)
        for p in (s, g):
            assert x0 <= p[0] <= x1 and y0 <= p[1] <= y1
        assert heldout.MIN_DISTANCE <= np.linalg.norm(g - s) <= heldout.MAX_DISTANCE
    assert not np.array_equal(heldout.random_scenarios(4, seed=6)[0][1], a[0][1])


def test_run_and_score_agree():
    x = trajectories.load_submission()
    start, goal = evaluate.scenario_positions(5, 3)
    d, t = heldout.run(x, 5, start, goal)
    assert d == 0.0 and heldout.score(x, 5, start, goal) == pytest.approx((1 + d) * t)


def test_official_lengths_follow_the_official_distances():
    pool = heldout.official_distances()
    a = heldout.random_scenarios(5, seed=3, lengths="official")
    assert len(a) == 30
    for m, s, g in a:
        d = np.linalg.norm(g - s)
        assert np.min(np.abs(d / pool - 1)) <= 0.1 + 1e-9          # within 10 % of some official distance
        x0, x1, y0, y1 = heldout.allowed_box(m)
        assert x0 <= g[0] <= x1 and y0 <= g[1] <= y1
    uniform = heldout.random_scenarios(5, seed=3)
    assert np.mean([np.linalg.norm(g - s) for _, s, g in a]) > np.mean([np.linalg.norm(g - s) for _, s, g in uniform])


def test_recorded_new_path_matches_the_held_out_score():
    m, start, goal = heldout.random_scenarios(1, seed=11)[3]
    before = heldout.scenario_table().clone()
    x = trajectories.load_submission()
    p = trajectories.record_new(x, m, start, goal)
    assert p.score == pytest.approx(heldout.score(x, m, start, goal), abs=1e-9)
    assert np.allclose(p.xy[0], start, atol=1e-3) and p.scenario_id == -1
    assert heldout.scenario_table().equal(before)
