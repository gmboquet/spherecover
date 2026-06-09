import math
from fractions import Fraction

import numpy as np
import pytest

import spherecover as sc


def test_theorem_n_recovers_wendel_at_hemisphere():
    for n in range(1, 12):
        lhs = sc.min_enclosing_cap_cdf(n, math.pi / 2, dim=2)
        rhs = float(sc.wendel_noncoverage_probability(n, 2))
        assert lhs == pytest.approx(rhs, abs=1e-12)


def test_theorem_n_n3_polynomial():
    # P(R_3 <= beta) = 9 p^2 - 10 p^3
    for beta in [0.3, 0.7, 1.1, math.pi / 2]:
        p = math.sin(beta / 2) ** 2
        assert sc.min_enclosing_cap_cdf(3, beta, dim=2) == pytest.approx(9 * p**2 - 10 * p**3)


def test_large_cap_coverage_matches_simulation():
    rng = np.random.default_rng(0)
    for alpha_deg in (100, 120, 140):
        alpha = math.radians(alpha_deg)
        exact = sc.coverage_probability(6, alpha, dim=2, method="exact")
        mc = sc.coverage_probability_mc(6, alpha, dim=2, trials=4000, rng=rng)
        assert abs(exact - mc) < 0.03


def test_coverage_below_hemisphere_rejected():
    with pytest.raises(ValueError):
        sc.coverage_probability(5, math.radians(60), dim=2, method="exact")


def test_s3_three_point_law_endpoints_and_simulation():
    # the S^3, n=3 closed form is reached through the general min_enclosing_cap_cdf
    assert sc.min_enclosing_cap_cdf(3, math.pi / 2, dim=3) == pytest.approx(1.0, abs=1e-9)
    assert sc.min_enclosing_cap_cdf(3, 0.0, dim=3) == 0.0
    # spot-check against direct smallest-enclosing-cap simulation on S^3
    rng = np.random.default_rng(1)
    beta = math.radians(60)
    hits = 0
    trials = 4000
    for _ in range(trials):
        P = sc.sample_uniform_sphere(3, dim=3, rng=rng)
        rN = sc.simulate.min_enclosing_cap_radius_mc(P, n_probe=8000, rng=rng)
        hits += int(rN <= beta)
    assert abs(sc.min_enclosing_cap_cdf(3, beta, dim=3) - hits / trials) < 0.04


def test_wendel_is_exact_fraction():
    assert isinstance(sc.wendel_noncoverage_probability(5, 2), Fraction)
    # S^2, n=4: (16-4+2)/16 = 14/16 = 7/8
    assert sc.wendel_noncoverage_probability(4, 2) == Fraction(7, 8)
