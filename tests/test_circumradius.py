import math

import numpy as np
import pytest

import spherecover as sc
from spherecover._quad import gauss_legendre


def test_s2_density_closed_form():
    for r in [0.2, 0.7, 1.2]:
        assert sc.circumradius_density(r, dim=2) == pytest.approx(1.5 * math.sin(r) ** 3)


def test_density_integrates_to_one_all_dims():
    for dim in (2, 3, 4, 5):
        total = gauss_legendre(
            lambda t: np.array([sc.circumradius_density(float(x), dim) for x in t]),
            1e-6, math.pi / 2 - 1e-6, n=400,
        )
        assert total == pytest.approx(1.0, abs=2e-3)


def test_cdf_endpoints_and_monotone():
    for dim in (2, 3, 4):
        assert sc.circumradius_cdf(0.0, dim) == 0.0
        assert sc.circumradius_cdf(math.pi / 2, dim) == pytest.approx(1.0, abs=1e-9)
        vals = [sc.circumradius_cdf(r, dim) for r in np.linspace(0.05, 1.5, 12)]
        assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))


def test_s2_circumradius_matches_simulation():
    # density of the minor circumradius of 3 uniform points on S^2
    rng = np.random.default_rng(0)
    trials = 60000
    radii = []
    for _ in range(trials):
        P = sc.sample_uniform_sphere(3, dim=2, rng=rng)
        nrm = np.cross(P[1] - P[0], P[2] - P[0])
        nrm /= np.linalg.norm(nrm)
        r = math.acos(min(1.0, abs(float(np.dot(nrm, P[0])))))
        radii.append(r)
    emp = np.mean([r <= 0.8 for r in radii])
    assert abs(sc.circumradius_cdf(0.8, dim=2) - emp) < 0.01
