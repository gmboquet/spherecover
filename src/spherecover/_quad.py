"""Internal numerical helpers (numpy only).

A small fixed-order Gauss--Legendre rule is enough for every integral in this
package: the integrands are smooth on a bounded interval. Nodes and weights come
from :func:`numpy.polynomial.legendre.leggauss`, so there is no SciPy dependency.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["gauss_legendre", "sphere_surface_area"]


def gauss_legendre(f, a: float, b: float, n: int = 256) -> float:
    """Integrate a vectorised scalar function ``f`` over ``[a, b]``.

    ``f`` must accept a NumPy array of evaluation points and return an array of
    the same shape. ``n`` is the number of Gauss--Legendre nodes (default 256,
    which integrates the smooth trigonometric integrands here to ~machine
    precision).
    """

    x, w = np.polynomial.legendre.leggauss(n)
    half = 0.5 * (b - a)
    mid = 0.5 * (b + a)
    return float(half * np.sum(w * f(half * x + mid)))


def sphere_surface_area(m: int) -> float:
    r"""Surface area :math:`\mathcal O_m` of the unit sphere :math:`S^m\subset\mathbb R^{m+1}`.

    :math:`\mathcal O_m = 2\pi^{(m+1)/2}/\Gamma\!\big(\tfrac{m+1}{2}\big)`.
    For example :math:`\mathcal O_1 = 2\pi`, :math:`\mathcal O_2 = 4\pi`.
    """

    if m < 0:
        raise ValueError("need m >= 0")
    return 2.0 * math.pi ** ((m + 1) / 2.0) / math.gamma((m + 1) / 2.0)
