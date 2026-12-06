"""Recorded rover paths must be the official simulation itself: same score, consistent positions and forms."""

import importlib

import numpy as np
import pytest

import esa_problem
import evaluate
import trajectories


@pytest.fixture(scope="module")
def submission():
    return trajectories.load_submission()


@pytest.fixture(scope="module")
def path(submission):
    return trajectories.record(submission, 5, 3)          # map 6, scenario 4: short run (~200 steps)


def test_submission_is_inside_the_official_bounds(submission):
    lower, upper = map(np.array, esa_problem.load_udp("morphing-rovers").get_bounds())
    assert len(submission) == 19133
    assert np.all(lower <= submission) and np.all(submission <= upper)


def test_recorded_score_is_the_official_scenario_score(submission, path):
    assert path.score == pytest.approx(evaluate.scenario_score(submission, 5, 3), abs=1e-12)


def test_candidate_scores_are_the_official_scenario_scores(submission):
    import controller
    cands = [submission, controller.add_terminal_offset(submission, 0.0, 0.0)]
    ev = evaluate.Evaluator(workers=1)
    assert ev.candidate_scores(cands, (5, 3)) == [evaluate.scenario_score(c, 5, 3) for c in cands]
    assert ev.simulations == 2


def test_path_starts_at_the_landing_site_and_ends_at_the_sample(path):
    official = importlib.import_module("official.morphing-rovers")
    assert np.allclose(path.xy[0], path.start)
    assert path.reached
    assert np.linalg.norm(path.xy[-1] - path.goal) <= official.SAMPLE_RADIUS
    assert np.linalg.norm(path.xy[-2] - path.goal) > official.SAMPLE_RADIUS   # stops at the first step inside


def test_steps_respect_the_speed_limit_and_forms_are_valid(path):
    official = importlib.import_module("official.morphing-rovers")
    steps = np.linalg.norm(np.diff(path.xy, axis=0), axis=1)
    assert np.all(steps <= official.MAX_VELOCITY + 1e-4)
    assert len(path.mode) == len(path.efficiency) == len(path.xy)
    assert set(np.unique(path.mode)) <= {0, 1, 2, 3}
    assert path.mode[0] == 0                                    # every run starts in the first form
    assert np.all((0 <= path.efficiency) & (path.efficiency <= 1))


def test_time_is_the_number_of_steps_over_the_minimum(path):
    official = importlib.import_module("official.morphing-rovers")
    t_min = np.linalg.norm(path.goal - path.start) / official.MAX_VELOCITY
    steps = len(path.xy) - 1
    assert path.t == pytest.approx((steps - 1) / t_min, rel=1e-6)   # official counts from step 0


def test_outcome_tells_the_three_endings_apart():
    official = importlib.import_module("official.morphing-rovers")
    assert trajectories.MAX_STEPS == official.SIM_TIME_STEPS
    make = lambda n, d: trajectories.RoverPath(0, 0, np.zeros((n + 1, 2)), np.zeros(n + 1, int), np.ones(n + 1),
                                               np.zeros(2), np.ones(2), d, 1.0)
    assert make(120, 0.0).outcome == "reached"
    assert make(500, 0.3).outcome == "time over"
    assert make(424, 0.001).outcome == "left the area"


def test_switches_counts_form_changes():
    p = trajectories.RoverPath(0, 0, np.zeros((6, 2)), np.array([0, 0, 2, 2, 1, 1]), np.ones(6),
                               np.zeros(2), np.ones(2), 0.0, 1.0)
    assert p.switches == 2 and p.score == 1.0 and p.reached


def test_heightmap_is_flipped_to_simulator_coordinates():
    udp = esa_problem.load_udp("morphing-rovers")
    raw = udp.env.heightmaps[2].numpy()
    hm = trajectories.heightmap(2)
    h = raw.shape[0]
    x, y = 700, 1200
    assert hm[y, x] == raw[h - 1 - y, x]


def test_animation_frames_cover_the_whole_run_in_order():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import rover_animation
    for n in (1, 2, 7, 188, 501):
        steps = rover_animation.frame_steps(n)
        moving = steps[:len(steps) - rover_animation.HOLD]
        assert moving[0] == 0 and moving[-1] == n - 1            # starts at the landing site, ends at the end
        assert all(0 < b - a <= rover_animation.STEPS_PER_FRAME for a, b in zip(moving, moving[1:]))
        assert steps[len(moving):] == [n - 1] * rover_animation.HOLD


def _scripts():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


@pytest.mark.parametrize("xy, goal", [([[10, 3000], [60, 3100]], [80, 3140]),          # map corner
                                      ([[1400, 1500], [1500, 1600]], [1520, 1610]),     # middle
                                      ([[2700, 50], [2790, 20]], [2795, 5])])           # other corner
def test_viewer_window_is_square_on_the_map_and_holds_the_path(xy, goal):
    _scripts()
    import rover_viewer
    xy = np.array(xy, dtype=float)
    p = trajectories.RoverPath(4, 0, xy, np.zeros(len(xy), int), np.ones(len(xy)), xy[0], np.array(goal, float), 0.0, 1.0)
    height, width = 3154, 2800                                    # map 5 is not square
    x0, x1, y0, y1 = rover_viewer.square_box(p, height, width)
    assert x1 - x0 == y1 - y0 > 0
    assert 0 <= x0 and x1 <= width and 0 <= y0 and y1 <= height
    pts = np.vstack([xy, [goal]])
    assert np.all((x0 <= pts[:, 0]) & (pts[:, 0] <= x1) & (y0 <= pts[:, 1]) & (pts[:, 1] <= y1))


def test_viewer_template_has_one_data_slot():
    from pathlib import Path
    text = (Path(__file__).resolve().parent.parent / "scripts" / "rover_viewer_template.html").read_text(encoding="utf-8")
    assert text.count("/*DATA*/null") == 1


def test_viewer_puts_held_out_paths_in_their_own_group(submission):
    # the shown fitness is the mean of the official paths only; a held-out path (scenario_id = -1) is "new"
    _scripts()
    import json
    import layout
    import rover_viewer
    xy = np.array([[1400.0, 1500.0], [1410.0, 1505.0]])
    def fake(scenario_id, score):
        return trajectories.RoverPath(4, scenario_id, xy, np.zeros(2, int), np.ones(2), xy[0], xy[1], 0.0, score)
    html = rover_viewer.build([fake(0, 2.0), fake(1, 3.0)], layout.masks(submission), [fake(-1, 9.0)],
                              [None, fake(1, 4.0), None])
    start = html.index('{"scenarios"')
    data, _ = json.JSONDecoder().raw_decode(html[start:])
    assert [s["group"] for s in data["scenarios"]] == ["official", "official", "new"]
    assert data["scenarios"][2]["name"] == "map 5 · new 1"
    assert data["fitness"] == 2.5
    assert data["scenarios"][1]["ghost"]["score"] == 4.0 and data["scenarios"][0]["ghost"] is None


def test_stage_figure_distance_is_per_step():
    _scripts()
    import stage_paths
    xy = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]])
    p = trajectories.RoverPath(0, 0, xy, np.zeros(3, int), np.ones(3), xy[0], np.array([3.0, 4.0]), 0.0, 1.0)
    assert np.allclose(stage_paths.distance(p), [5.0, 4.0, 0.0])


def test_race_gif_keeps_the_form_colours_exact():
    _scripts()
    from PIL import Image
    import race_animation
    from matplotlib.colors import to_rgb
    frame = Image.new("RGB", (40, 20), (120, 120, 120))
    import rover_animation
    pal = rover_animation.shared_palette(frame, race_animation.FIXED).getpalette()
    colours = {tuple(pal[i:i + 3]) for i in range(0, len(pal), 3)}
    for c in race_animation.FIXED:
        assert tuple(round(255 * v) for v in to_rgb(c)) in colours
    assert race_animation.race_frames(5, 9)[:6] == [0, 2, 4, 6, 8, 8]          # up to the end of the longer run


def test_speeds_of_all_forms_contain_the_official_speed_of_the_active_form(path):
    # record() logs velocity_function of all 4 forms on the terrain of every step; the active form's value
    # must be exactly what the official Record class stored, and the best form at least as fast
    k = np.arange(1, len(path.xy))
    assert path.speeds.shape == (len(path.xy) - 1, 4)
    active = path.speeds[k - 1, path.mode[k - 1]]
    assert np.array_equal(active, path.efficiency[k])
    assert np.all(path.speeds.max(axis=1) >= active)
    assert 0.0 < path.in_best_form <= 1.0


def test_locked_steps_follow_the_official_cooldown():
    # a form change after step 2 locks steps 3..10 (8 steps), step 11 is free again
    mode = np.array([0, 0, 1] + [1] * 12)
    p = trajectories.RoverPath(0, 0, np.zeros((15, 2)), mode, np.ones(15), np.zeros(2), np.ones(2), 0.0, 1.0)
    locked = p.locked_steps                                  # index v-1 = step v
    assert not locked[:2].any()
    assert locked[2:10].all() and not locked[10:].any()


def test_recorded_form_changes_respect_the_cooldown(path):
    # the official run never changes form on a step that locked_steps calls locked
    changed = path.mode[1:] != path.mode[:-1]
    assert not np.any(changed & path.locked_steps)


def test_morph_gain_compares_new_and_old_form_until_the_next_change():
    _scripts()
    import form_speeds
    mode = np.array([0, 0, 1, 1, 1, 0])                      # change to 1 after step 2, back to 0 after step 5
    speeds = np.array([[0.5, 0.1], [0.5, 0.1], [0.2, 0.9], [0.3, 0.6], [0.4, 0.4]])
    p = trajectories.RoverPath(0, 0, np.zeros((6, 2)), mode, np.ones(6), np.zeros(2), np.ones(2), 0.0, 1.0,
                               speeds=speeds)
    # first change: steps 3, 4, 5 in form 1 instead of 0 -> (0.9-0.2) + (0.6-0.3) + (0.4-0.4) = 1.0
    # second change: no step left in the run -> 0
    assert np.allclose(form_speeds.morph_gains(p), [1.0, 0.0])
