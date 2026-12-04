"""The algorithm registry used by `python tasks.py run`: signatures and the cheap algorithms end to end."""

import inspect
import random

import numpy as np
import pytest

import algorithms
import esa_problem
import layout
from vsi.measure import Meter


@pytest.fixture(scope="module")
def udp():
    return esa_problem.load_udp("morphing-rovers")


def test_every_algorithm_has_the_registry_signature():
    for name, algo in algorithms.ALGORITHMS.items():
        params = list(inspect.signature(algo).parameters)
        assert params[:4] == ["udp", "budget_seconds", "meter", "rng"], name


@pytest.mark.parametrize("name", ["official_example", "hand_designed"])
def test_cheap_algorithms_return_valid_chromosomes(udp, name):
    with Meter() as meter:
        [x] = algorithms.ALGORITHMS[name](udp, 1.0, meter, random.Random(0))
    assert meter.evaluated == 1
    lower, upper = map(np.array, udp.get_bounds())
    assert len(x) == layout.CHROMOSOME_SIZE == len(lower)
    assert np.all(lower <= x) and np.all(x <= upper)
    # the full fitness (30 scenarios, minutes) is checked in test_example.py and in the results table
