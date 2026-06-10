"""Exact smallest-enclosing-cap statistic (numpy-only)."""

import math

import numpy as np

import spherecover as sc


def test_single_point_cap_is_a_point():
    c, r = sc.smallest_enclosing_cap(np.array([[0.0, 0.0, 1.0]]))
    assert r == 0.0
    assert np.allclose(c, [0.0, 0.0, 1.0])


def test_orthonormal_octant_closed_form():
    # the three basis vectors: closest hull point is the centroid (1/3,1/3,1/3),
    # so cos R = 1/sqrt(3) and the centre is (1,1,1)/sqrt(3).
    P = np.eye(3)
    c, r = sc.smallest_enclosing_cap(P)
    assert r == math.acos(1.0 / math.sqrt(3.0)) or abs(r - math.acos(1 / math.sqrt(3))) < 1e-6
    assert np.allclose(c, np.ones(3) / math.sqrt(3.0), atol=1e-6)
    # every point is within the cap
    assert np.all(np.arccos(np.clip(P @ c, -1, 1)) <= r + 1e-9)


def test_radius_is_tight_smallest():
    # a tight cluster around the north pole spanning a known half-angle
    rng = np.random.default_rng(0)
    theta = math.radians(8.0)
    pts = []
    for _ in range(40):
        phi = rng.uniform(0, 2 * math.pi)
        t = theta * math.sqrt(rng.uniform())  # within the cone of half-angle theta
        pts.append([math.sin(t) * math.cos(phi), math.sin(t) * math.sin(phi), math.cos(t)])
    P = np.array(pts)
    c, r = sc.smallest_enclosing_cap(P)
    # contains all points ...
    assert np.all(np.arccos(np.clip(P @ c, -1, 1)) <= r + 1e-9)
    # ... and is no larger than the generating cone
    assert r <= theta + 1e-6


def test_agrees_with_monte_carlo_probe_estimate():
    from spherecover.simulate import min_enclosing_cap_radius_mc

    rng = np.random.default_rng(3)
    P = sc.sample_uniform_sphere(6, 2, rng)
    # only meaningful when the sample lies in a hemisphere (exact regime)
    _, r_exact = sc.smallest_enclosing_cap(P)
    if r_exact < math.pi / 2 - 0.05:
        r_mc = min_enclosing_cap_radius_mc(P, n_probe=60000, rng=np.random.default_rng(4))
        assert abs(r_exact - r_mc) < 0.03


def test_points_spanning_more_than_hemisphere_return_half_pi():
    # antipodal-ish spread: origin is inside the hull
    P = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0], [0, 0, 1.0]])
    _, r = sc.smallest_enclosing_cap(P)
    assert r == math.pi / 2.0
