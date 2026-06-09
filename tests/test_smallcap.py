import math

import numpy as np
import pytest

import spherecover as sc


def test_general_s1_integral_matches_closed_form():
    # the all-dimensions S_1 integral must reproduce the S^2 closed form (k=1)
    for n in (6, 9, 14):
        for alpha_deg in (40, 60, 80):
            alpha = math.radians(alpha_deg)
            closed = sc.bonferroni_term(n, alpha, 1, dim=2)
            integ = sc.expected_empty_circumcaps(n, alpha, dim=2)
            assert integ == pytest.approx(closed, rel=2e-3)


def test_s1_is_upper_bound_on_noncoverage():
    rng = np.random.default_rng(0)
    n, alpha = 8, math.radians(75)
    s1 = sc.bonferroni_term(n, alpha, 1)
    mc_cover = sc.coverage_probability_mc(n, alpha, dim=2, trials=3000, rng=rng)
    noncover = 1.0 - mc_cover
    assert noncover <= s1 + 0.02


def test_s1_equals_expected_empty_circumcap_count():
    rng = np.random.default_rng(2)
    n, alpha = 9, math.radians(70)
    counts = [
        sc.empty_circumcap_count(sc.sample_uniform_sphere(n, 2, rng), alpha)
        for _ in range(3000)
    ]
    assert abs(np.mean(counts) - sc.bonferroni_term(n, alpha, 1)) < 0.1


def test_bonferroni_bracket_contains_truth():
    rng = np.random.default_rng(3)
    n, alpha = 10, math.radians(72)
    s1 = sc.bonferroni_term(n, alpha, 1)
    s2 = sc.bonferroni_term(n, alpha, 2, n_config=30000, seed=0)
    lower, upper = sc.bonferroni_bounds(n, alpha, higher_terms=[s2])
    mc_noncover = 1.0 - sc.coverage_probability_mc(n, alpha, dim=2, trials=3000, rng=rng)
    assert lower - 0.03 <= mc_noncover <= upper + 1e-9
    assert upper == pytest.approx(min(1.0, s1))


def test_bonferroni_default_is_union_bound():
    n, alpha = 7, math.radians(65)
    lower, upper = sc.bonferroni_bounds(n, alpha)
    assert lower is None
    assert upper == pytest.approx(min(1.0, sc.bonferroni_term(n, alpha, 1)))
