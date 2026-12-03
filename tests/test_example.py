"""The official example chromosome must give the official values in our evaluator and in the run script."""

import random

import numpy as np
import pytest

import algorithms
import esa_problem
from evaluate import scenario_score
from vsi.measure import Meter


def test_example_scenario_score_matches_the_official_code():
    udp = esa_problem.load_udp("morphing-rovers")
    x = udp.example()
    # map 1, scenario 1 of the official example (value printed by udp.pretty: 4.865)
    assert scenario_score(x, 0, 0) == pytest.approx(4.865, abs=1e-3)


def test_run_script_returns_the_example_unchanged():
    udp = esa_problem.load_udp("morphing-rovers")
    with Meter() as meter:
        [x] = algorithms.official_example(udp, 1.0, meter, random.Random(0))
    assert np.array_equal(x, udp.example())
