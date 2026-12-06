"""Exact Mann-Whitney and sign tests against values computed by hand and by brute force."""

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


def test_u_distribution_counts_every_split():
    from math import comb
    for n, m in [(1, 1), (2, 3), (5, 5), (7, 4)]:
        counts = stats.u_counts(n, m)
        assert len(counts) == n * m + 1 and sum(counts) == comb(n + m, n)
        assert counts == counts[::-1]                                   # U and nm - U are symmetric


def test_dynamic_programme_equals_brute_force():
    import numpy as np
    rng = np.random.default_rng(0)
    for n, m in [(3, 3), (4, 5), (5, 5), (6, 4)]:
        for _ in range(5):
            a, b = rng.normal(0, 1, n), rng.normal(0.7, 1, m)            # continuous: no ties
            assert stats.mann_whitney_p_dp(a, b) == pytest.approx(stats._mann_whitney_p_enumerate(a, b))


def test_ten_against_ten_complete_separation():
    # 2 extreme splits out of C(20, 10) = 184 756: computed by the DP in milliseconds
    assert stats.mann_whitney_p(list(range(10)), list(range(10, 20))) == pytest.approx(2 / 184756)


@pytest.mark.parametrize("better, worse", [(0, 0), (1, 0), (3, 3), (5, 1), (0, 8), (7, 2), (6, 6), (9, 1)])
def test_sign_test_equals_brute_force(better, worse):
    if better + worse == 0:
        assert stats.sign_test_p(0, 0) == 1.0
        return
    assert stats.sign_test_p(better, worse) == pytest.approx(stats._sign_test_p_enumerate(better, worse), abs=1e-12)


def test_sign_test_known_values():
    assert stats.sign_test_p(10, 0) == pytest.approx(2 / 2 ** 10)        # all ten better
    assert stats.sign_test_p(5, 5) == 1.0
    assert stats.sign_test_p(39, 19) < 0.05 < stats.sign_test_p(18, 13)
