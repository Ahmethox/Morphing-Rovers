"""The fast 1-D simulator must follow the official rules on hand-made tracks."""

import numpy as np
import pytest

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


def _brute_force_steps(v, length, p=0, mode=0, c=0, depth=0):
    """Try every morph decision sequence (exponential, only for tiny tracks)."""
    n = v.shape[1]
    if length - p <= fastsim.RADIUS:
        return 0
    nxt = min(p + max(1, int(round(fastsim.MAX_V * v[mode, p]))), n - 1)
    if c > 0:
        return 1 + _brute_force_steps(v, length, nxt, mode, c - 1, depth + 1)
    best = int(v[:, p].argmax())
    options = [_brute_force_steps(v, length, nxt, mode, 0, depth + 1)]
    if best != mode:
        options.append(_brute_force_steps(v, length, nxt, best, fastsim.COOLDOWN, depth + 1))
    return 1 + min(options)


@pytest.mark.parametrize("seed", range(10))
def test_dp_morph_schedule_equals_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = 70
    v = rng.uniform(0.12, 1.0, (3, n))
    assert fastsim.optimal_schedule_steps(v, n - 1.0) == _brute_force_steps(v, n - 1.0)


def test_dp_is_never_worse_than_the_threshold_policy():
    rng = np.random.default_rng(3)
    v = rng.uniform(0.12, 1.0, (4, 400))
    dp = fastsim.optimal_schedule_steps(v, 399.0)
    for theta in [0.3, 0.6, 1.0]:
        policy_steps = fastsim.run_track(v, 399.0, theta) * (399.0 / 11)
        assert dp <= round(policy_steps) + 2      # +2: the policy uses unrounded positions


def test_track_resolution_does_not_change_a_uniform_track():
    v1 = np.full((4, 400), 0.6)
    v4 = np.full((4, 1597), 0.6)                 # same 399 px track sampled every 0.25 px
    assert fastsim.run_track(v1, 399.0, 0.5, res=1.0) == fastsim.run_track(v4, 399.0, 0.5, res=0.25)


def test_lookahead_with_zero_window_is_run_track():
    rng = np.random.default_rng(5)
    for _ in range(20):
        v = rng.uniform(0.12, 1.0, (4, 400))
        for theta in (0.3, 0.6, 1.0):
            assert fastsim.run_track_lookahead(v, 380.0, theta, 0.0) == fastsim.run_track(v, 380.0, theta)


def test_lookahead_avoids_a_short_detour():
    # form 1 is faster only on a 5-pixel bump: a greedy rover morphs into it and pays the cooldown twice,
    # a rover that looks 30 px ahead stays in form 0
    v = np.full((2, 600), 0.5)
    v[1] = 0.2
    v[1, 100:105] = 0.9
    greedy = fastsim.run_track(v, 590.0, 1.0)
    ahead = fastsim.run_track_lookahead(v, 590.0, 1.0, 30.0)
    assert ahead < greedy


def test_track_velocity_cache_is_exact_and_not_pickled():
    import pickle
    from masks import velocity_matrix
    rng = np.random.default_rng(9)
    tr = fastsim.Track(50.0, rng.normal(1, 3, (51, 11, 11)))
    forms = rng.normal(1, 3, (4, 11, 11))
    first = tr.velocities(forms)
    assert np.array_equal(first, velocity_matrix(forms, tr.patches))
    assert np.array_equal(tr.velocities(forms * 2), velocity_matrix(forms * 2, tr.patches))   # cache reused
    copy = pickle.loads(pickle.dumps(tr))
    assert "_prepared" not in copy.__dict__ and np.array_equal(copy.velocities(forms), first)


def test_load_tracks_round_trip(tmp_path):
    import pickle
    rng = np.random.default_rng(3)
    tracks = [fastsim.Track(20.0, rng.normal(1, 3, (21, 11, 11))) for _ in range(2)]
    forms = rng.normal(1, 3, (4, 11, 11))
    tracks[0].velocities(forms)                          # fills the cache, which must not be saved
    with open(tmp_path / "t.pkl", "wb") as fh:
        pickle.dump(tracks, fh)
    loaded = fastsim.load_tracks(str(tmp_path / "t.pkl"))
    assert [t.length for t in loaded] == [t.length for t in tracks]
    assert np.array_equal(loaded[0].velocities(forms), tracks[0].velocities(forms))


def test_gate_all_true_is_the_threshold_policy_and_all_false_never_morphs():
    rng = np.random.default_rng(11)
    for _ in range(20):
        v = rng.uniform(0, 1, (4, 200))
        L, th = rng.uniform(60, 199), rng.uniform(0.2, 0.9)
        assert fastsim.run_track(v, L, th, gate=np.ones_like(v, bool)) == fastsim.run_track(v, L, th)
        # never asking to morph = threshold 0 (no speed is below 0): the rover keeps form 0
        assert fastsim.run_track(v, L, th, gate=np.zeros_like(v, bool)) == fastsim.run_track(v, L, 0.0)


def test_lookahead_gate_against_a_direct_replay():
    """run_track_lookahead (a gate of run_track) equals a direct replay of the look-ahead rule."""
    rng = np.random.default_rng(12)
    for _ in range(20):
        v = rng.uniform(0, 1, (4, 150))
        L, th, w = rng.uniform(40, 149), rng.uniform(0.2, 0.9), int(rng.integers(1, 20))
        best = v.argmax(axis=0)
        ahead = np.array([[v[i, p:p + w + 1].mean() for p in range(150)] for i in range(4)])
        pos, mode, cooldown, e_prev, expected = 0.0, 0, 0, 0.0, None
        for step in range(fastsim.MAX_TIME):
            p = min(int(round(pos)), 149)
            vel = v[mode, p]
            if cooldown == 0 and e_prev < th and ahead[best[p], p] > ahead[mode, p]:
                if best[p] != mode:
                    cooldown = fastsim.COOLDOWN + 1
                mode = best[p]
            cooldown = max(cooldown - 1, 0)
            e_prev, pos = vel, pos + fastsim.MAX_V * vel
            if L - pos <= fastsim.RADIUS:
                expected = step / (L / fastsim.MAX_V)
                break
        if expected is None:
            expected = (1 + max(L - pos, 0.0) / L) * fastsim.MAX_TIME / (L / fastsim.MAX_V)
        assert fastsim.run_track_lookahead(v, L, th, float(w)) == pytest.approx(expected, abs=1e-12)
