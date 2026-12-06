"""The hand-designed controller must turn the rover exactly towards the target."""

import importlib

import numpy as np
import pytest
import torch

import controller
import layout
import esa_problem


@pytest.fixture(scope="module")
def official():
    esa_problem.load_udp("morphing-rovers")
    return importlib.import_module("official.morphing-rovers")


def _state(angle_over_pi):
    # [efficiency, cooldown, angle/pi, distance, orientation, one-hot mode (4)]
    return torch.Tensor([0.5, 0.0, angle_over_pi, 0.7, 0.1, 1, 0, 0, 0])


@pytest.mark.parametrize("angle", [-np.pi, -1.0, -0.3, 0.0, 0.2, 0.7, 2.5])
def test_turn_command_is_the_clipped_angle_error(official, angle):
    rover = official.Rover(controller.steering_chromosome(gain=4.0))
    rover.reset(torch.Tensor([300.0, 300.0]))
    terrain = torch.rand(89, 89)                       # terrain must not matter
    mode_cmd, turn_cmd, _ = rover.Control(terrain, _state(angle / np.pi), rover.latent_state)
    omega = float(turn_cmd[0]) * official.MAX_DA
    assert omega == pytest.approx(np.clip(angle, -np.pi / 4, np.pi / 4), abs=1e-5)
    assert float(mode_cmd[0]) > 0                      # always asks for the best form


def test_chromosome_is_inside_the_official_bounds():
    udp = esa_problem.load_udp("morphing-rovers")
    lower, upper = map(np.array, udp.get_bounds())
    x = controller.steering_chromosome()
    assert len(x) == 19133
    assert np.all(lower <= x) and np.all(x <= upper)


@pytest.mark.parametrize("efficiency,should_morph", [(0.1, True), (0.39, True), (0.41, False), (0.9, False)])
def test_threshold_policy_morphs_only_when_slow(official, efficiency, should_morph):
    rover = official.Rover(controller.steering_chromosome(theta=0.4))
    rover.reset(torch.Tensor([300.0, 300.0]))
    state = _state(0.3)
    state[0] = efficiency
    mode_cmd, turn_cmd, _ = rover.Control(torch.rand(89, 89), state, rover.latent_state)
    assert (float(mode_cmd[0]) > 0) == should_morph
    assert float(turn_cmd[0]) * official.MAX_DA == pytest.approx(min(0.3 * np.pi, np.pi / 4), abs=1e-5)


def test_shape_vector_round_trip():
    rng = np.random.default_rng(3)
    lower, upper = controller.shape_bounds()
    z = np.clip(rng.normal(0, 5, controller.SHAPE_GENES), lower, upper)
    z[-1] = 0.37
    x = controller.shape_chromosome(z, gain=6.5)
    assert np.allclose(controller.shape_vector(x), z)
    assert controller.read_theta(x) == pytest.approx(0.37)
    assert controller.read_gain(x) == pytest.approx(6.5)
    assert controller.shape_forms(z).shape == (4, 11, 11)


def test_shape_bounds_match_the_official_mask_bounds():
    lower, upper = controller.shape_bounds()
    assert len(lower) == controller.SHAPE_GENES == 485
    assert (lower[-1], upper[-1]) == (0.0, 1.0)
    assert all(lower[c] == 1e-16 for c in layout.MASK_CENTRES)
    assert np.sum(lower[:-1] == -100.0) == 484 - 4 and np.all(upper[:-1] == 100.0)


@pytest.mark.parametrize("distance, near", [(1.0, 0.0), (0.5, 0.0), (0.05, 0.0), (0.035, 0.25), (0.02, 1.0), (0.0, 1.0)])
def test_terminal_offset_acts_only_close_to_the_sample(official, distance, near):
    import trajectories
    x = controller.add_terminal_offset(trajectories.load_submission(), radius=0.03, offset_deg=0.0)  # no offset
    y = controller.add_terminal_offset(x, radius=0.03, offset_deg=-20.0)
    lower, upper = map(np.array, esa_problem.load_udp("morphing-rovers").get_bounds())
    assert np.all(lower <= y) and np.all(y <= upper)
    terrain = torch.rand(89, 89)
    state = torch.Tensor([0.5, 0.0, 0.05, distance, 0.1, 1, 0, 0, 0])
    outs = []
    for chrom in (x, y):
        rover = official.Rover(chrom)
        rover.reset(torch.Tensor([300.0, 300.0]))
        outs.append([float(v[0]) for v in rover.Control(terrain, state, rover.latent_state)[:2]])
    (m0, t0), (m1, t1) = outs
    assert m1 == pytest.approx(m0, abs=1e-6)                        # morph command untouched
    gain = controller.read_gain(x)
    assert t1 - t0 == pytest.approx(near * gain * (-20.0 / 180.0), abs=1e-5)


def test_submission_carries_the_terminal_offset():
    import trajectories
    x = trajectories.load_submission()
    c = 2 * layout.get_block(x, "b_h2")[controller.WIRE]
    radius = layout.get_block(x, "b_h1")[controller.WIRE_NEAR] / controller.NEAR_SHARPNESS
    assert c * 180 == pytest.approx(-14.0) and radius == pytest.approx(0.008)
    assert np.array_equal(controller.add_terminal_offset(x, 0.008, -14.0), x)       # applying it again changes nothing


@pytest.mark.parametrize("distance, near", [(1.0, 0.0), (0.2, 0.0), (0.08, 0.5), (0.03, 1.0)])
def test_endgame_threshold_only_changes_the_morph_command_close_to_the_sample(official, distance, near):
    import trajectories
    x = trajectories.load_submission()
    y = controller.add_endgame_threshold(x, radius=0.08, delta=0.2)
    lower, upper = map(np.array, esa_problem.load_udp("morphing-rovers").get_bounds())
    assert np.all(lower <= y) and np.all(y <= upper)
    terrain = torch.rand(89, 89)
    state = torch.Tensor([0.5, 0.0, 0.05, distance, 0.1, 1, 0, 0, 0])
    outs = []
    for chrom in (x, y):
        rover = official.Rover(chrom)
        rover.reset(torch.Tensor([300.0, 300.0]))
        outs.append([float(v[0]) for v in rover.Control(terrain, state, rover.latent_state)[:2]])
    (m0, t0), (m1, t1) = outs
    assert t1 == pytest.approx(t0, abs=1e-6)                        # steering untouched
    assert m1 - m0 == pytest.approx(-controller.SWITCH_GAIN * 0.2 * near, abs=1e-4)
