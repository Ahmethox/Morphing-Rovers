"""Exact Mann-Whitney test against values computed by hand."""

import pytest

import stats


def test_u_counts_pairs_and_ties():
    assert stats.mann_whitney_u([1, 2], [3, 4]) == 4
    assert stats.mann_whitney_u([3, 4], [1, 2]) == 0
    assert stats.mann_whitney_u([1, 2], [2, 3]) == 3.5


def test_complete_separation_of_3_vs_3():
    # 20 splits; only the two fully separated ones have |U - 4.5| = 4.5  ->  p = 2/20
    assert stats.mann_whitney_p([1, 2, 3], [4, 5, 6]) == pytest.approx(0.1)


def test_identical_samples_give_p_one():
    assert stats.mann_whitney_p([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_symmetric_in_the_two_samples():
    a, b = [0.3, 1.2, 0.8, 2.0], [1.5, 2.2, 0.9, 3.1]
    assert stats.mann_whitney_p(a, b) == pytest.approx(stats.mann_whitney_p(b, a))
