r"""Spherical geometry: cap areas and lens (two-cap intersection) areas.

All "areas" are normalised so the whole sphere has measure 1, i.e. they are
*fractions* of the total surface area. Angles are in radians; ``dim`` is the
dimension :math:`m` of the sphere :math:`S^m` (so :math:`S^2` is the ordinary
sphere, ``dim=2``).
"""

from __future__ import annotations

import math

import numpy as np

from ._quad import gauss_legendre

__all__ = ["cap_area_fraction", "spherical_lens_area_fraction"]


def cap_area_fraction(alpha: float, dim: int = 2) -> float:
    r"""Fraction of :math:`S^{\mathrm{dim}}` covered by a geodesic cap of angular
    radius ``alpha``.

    .. math::
        a(\alpha) = \frac{\int_0^\alpha \sin^{m-1}t\,dt}{\int_0^\pi \sin^{m-1}t\,dt},
        \qquad m = \mathrm{dim}.

    Closed forms are used for the circle (``dim=1``, :math:`a=\alpha/\pi`) and the
    ordinary sphere (``dim=2``, :math:`a=(1-\cos\alpha)/2`); higher dimensions use
    Gauss--Legendre quadrature.
    """

    if dim < 1:
        raise ValueError("need dim >= 1")
    if alpha <= 0.0:
        return 0.0
    if alpha >= math.pi:
        return 1.0
    if dim == 1:
        return alpha / math.pi
    if dim == 2:
        return (1.0 - math.cos(alpha)) / 2.0
    num = gauss_legendre(lambda t: np.sin(t) ** (dim - 1), 0.0, alpha)
    den = gauss_legendre(lambda t: np.sin(t) ** (dim - 1), 0.0, math.pi)
    return num / den


def spherical_lens_area_fraction(r1: float, r2: float, dist: float) -> float:
    r"""Normalised area :math:`\mu(D_1\cap D_2)` of the intersection ("lens") of two
    caps on :math:`S^2` of angular radii ``r1``, ``r2`` whose centres are an angular
    distance ``dist`` apart.

    Closed form via Gauss--Bonnet on the lens (interior angle :math:`\pi-\gamma` at
    each of the two boundary vertices):

    .. math::
        4\pi\,\mu = 2\pi - 2\gamma - 2\phi_1\cos r_1 - 2\phi_2\cos r_2,

    with :math:`\phi_1,\phi_2,\gamma` the angles of the spherical triangle with sides
    :math:`(\mathrm{dist}, r_1, r_2)`. Degenerate cases: ``0`` if the caps are
    disjoint (``dist >= r1 + r2``) and the smaller cap's area if one contains the
    other (``dist <= |r1 - r2|``). Valid for caps of any radius in :math:`(0,\pi)`.
    """

    if dist >= r1 + r2:
        return 0.0
    if dist <= abs(r1 - r2):
        return (1.0 - math.cos(min(r1, r2))) / 2.0

    def _ac(x: float) -> float:
        return math.acos(max(-1.0, min(1.0, x)))

    cphi1 = (math.cos(r2) - math.cos(dist) * math.cos(r1)) / (math.sin(dist) * math.sin(r1))
    cphi2 = (math.cos(r1) - math.cos(dist) * math.cos(r2)) / (math.sin(dist) * math.sin(r2))
    cgam = (math.cos(dist) - math.cos(r1) * math.cos(r2)) / (math.sin(r1) * math.sin(r2))
    phi1, phi2, gam = _ac(cphi1), _ac(cphi2), _ac(cgam)
    area = 2 * math.pi - 2 * gam - 2 * phi1 * math.cos(r1) - 2 * phi2 * math.cos(r2)
    return area / (4 * math.pi)
