"""scripts/selection_effect.py: the order-statistics estimate and the random nearby points."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import selection_effect  # noqa: E402
import controller  # noqa: E402
import layout  # noqa: E402


def test_expected_minimum_matches_exact_values():
    rng = np.random.default_rng(0)
    # exact: E[min of 1] = 0, E[min of 2] = -1/sqrt(pi); the minimum gets lower as n grows
    assert selection_effect.expected_min_standard_normal(1, rng) == pytest.approx(0.0, abs=0.03)
    assert selection_effect.expected_min_standard_normal(2, rng) == pytest.approx(-1 / np.sqrt(np.pi), abs=0.03)
    assert selection_effect.expected_min_standard_normal(100, rng, 2000) < \
        selection_effect.expected_min_standard_normal(10, rng, 2000)


def test_perturbation_stays_in_the_box():
    rng = np.random.default_rng(1)
    forms = np.random.default_rng(2).uniform(0.5, 2.0, (4, 11, 11))
    x = controller.steering_chromosome(forms=forms, theta=0.3, gain=4.0)
    for _ in range(20):
        y = selection_effect.perturb(x, rng)
        assert abs(controller.read_theta(y) - 0.3) <= 0.01 + 1e-12
        assert abs(controller.read_gain(y) - 4.0) <= 0.04 + 1e-12
        ratio = layout.masks(y) / layout.masks(x)
        assert np.all((ratio >= 0.98 - 1e-12) & (ratio <= 1.02 + 1e-12))
        assert np.allclose(ratio, ratio[:, :1, :1])      # every mask is scaled as a whole
