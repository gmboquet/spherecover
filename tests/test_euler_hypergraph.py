import math

import pytest

import spherecover as sc


def test_euler_envelope_at_hemisphere_is_wendel():
    for n in range(2, 12):
        env = sc.vacancy_expected_euler(n, math.pi / 2)
        wendel = float(sc.wendel_noncoverage_probability(n, 2))
        assert env == pytest.approx(wendel, abs=1e-12)


def test_euler_envelope_can_exceed_one_below_hemisphere():
    # the whole point: E[chi] is not a probability for small caps
    val = sc.cap_intersection_expected_euler(4, math.radians(110))
    # beta = 110deg > 90deg, vacancy gains topology
    assert val > 1.0


def test_euler_envelope_nerve_matches_closed_form_s2():
    # the per-sample Cech-nerve Euler characteristic, averaged, reproduces the S^2
    # closed form -- validating the general-dimension estimator
    n, alpha = 8, math.radians(72)
    closed = sc.vacancy_expected_euler(n, alpha, dim=2)
    nerve = sc.vacancy_expected_euler(n, alpha, dim=2, method="nerve",
                                      trials=1500, seed=0)
    assert nerve == pytest.approx(closed, abs=0.05)


def test_euler_envelope_higher_dimension_runs():
    # numeric Euler envelope in dimension > 2 (nerve Monte-Carlo) -- a finite value,
    # no NotImplementedError
    val = sc.vacancy_expected_euler(8, math.radians(70), dim=3, trials=400)
    assert math.isfinite(val)


def test_overlap_type_counts():
    assert len(sc.overlap_types(1)) == 1
    assert len(sc.overlap_types(2)) == 3
    assert len(sc.overlap_types(3)) == 12
    assert len(sc.overlap_types(4)) == 66


def test_overlap_multiplicities_sum_to_binomial():
    from spherecover.hypergraph import multiplicity

    for n in (8, 12, 20):
        for k in (2, 3):
            total = sum(multiplicity(n, j, aut) for j, aut in sc.overlap_types(k))
            assert total == math.comb(math.comb(n, 3), k)


def test_poisson_approx_in_unit_interval():
    p = sc.coverage_probability_poisson_approx(40, math.radians(45))
    assert 0.0 <= p <= 1.0
