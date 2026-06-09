r"""The circumradius density of :math:`m+1` uniform points on :math:`S^m`.

This is the analytic engine behind the leading small-cap term. For :math:`m+1`
i.i.d. uniform points on :math:`S^m` (equivalently :math:`d=m+1` points on
:math:`S^{d-1}`), the minor angular circumradius :math:`R\in[0,\pi/2]` of the unique
sphere through them has density

.. math::
    f_R(r) = \frac{\sin^{\,m^2-1} r}{\int_0^{\pi/2}\sin^{\,m^2-1} t\,dt},
    \qquad 0\le r\le \tfrac\pi2 ,

a classical Blaschke--Petkantschin computation. The exponent
:math:`m^2-1 = (m+1)(m-1) = d(d-2)`. On :math:`S^2` this is :math:`\tfrac32\sin^3 r`.
"""

from __future__ import annotations

import math

import numpy as np

from ._quad import gauss_legendre

__all__ = ["circumradius_density", "circumradius_cdf", "circumradius_exponent"]


def circumradius_exponent(dim: int) -> int:
    """The density exponent :math:`m^2-1` for the sphere :math:`S^{\\mathrm{dim}}`."""

    if dim < 1:
        raise ValueError("need dim >= 1")
    return dim * dim - 1


def _normaliser(dim: int) -> float:
    p = circumradius_exponent(dim)
    if p == 0:  # dim == 1: uniform on [0, pi/2]
        return math.pi / 2.0
    return gauss_legendre(lambda t: np.sin(t) ** p, 0.0, math.pi / 2.0)


def circumradius_density(r: float, dim: int = 2) -> float:
    r"""Density :math:`f_R(r)` of the minor circumradius of ``dim+1`` uniform points
    on :math:`S^{\mathrm{dim}}`, for :math:`r\in[0,\pi/2]` (zero outside).

    On :math:`S^2` this returns :math:`\tfrac32\sin^3 r`.
    """

    if r <= 0.0 or r >= math.pi / 2.0:
        return 0.0
    if dim == 2:
        return 1.5 * math.sin(r) ** 3
    p = circumradius_exponent(dim)
    return math.sin(r) ** p / _normaliser(dim)


def circumradius_cdf(r: float, dim: int = 2) -> float:
    r"""CDF :math:`\Pr(R\le r)` of the minor circumradius, :math:`r\in[0,\pi/2]`.

    On :math:`S^2` this is the closed form :math:`1-\tfrac32\cos r+\tfrac12\cos^3 r`.
    """

    if r <= 0.0:
        return 0.0
    if r >= math.pi / 2.0:
        return 1.0
    if dim == 2:
        return 1.0 - 1.5 * math.cos(r) + 0.5 * math.cos(r) ** 3
    p = circumradius_exponent(dim)
    num = gauss_legendre(lambda t: np.sin(t) ** p, 0.0, r)
    return num / _normaliser(dim)
