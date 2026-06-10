r"""The convex (large-cap) regime, :math:`\alpha\ge\pi/2`, and the smallest-enclosing
cap distribution.

Here the dual smallest-enclosing cap has radius :math:`\le\pi/2` and is convex, so the
coverage probability is governed by the classical BCL active-stratum formula. This
module implements the short closed forms used by the examples -- the two-term
:math:`S^2` law and the explicit :math:`S^3,\ n=3` law -- and otherwise falls back to
Monte-Carlo. The symbolic module exposes the BCL integral representation in general
dimension.

Everything is exposed through dimension-general entry points; ``method="auto"`` uses
an implemented closed form where one exists and Monte-Carlo otherwise.

The module also provides :func:`smallest_enclosing_cap`, the exact observed statistic
:math:`R_N` (centre and radius of the smallest cap enclosing a point set) whose null
CDF is :func:`min_enclosing_cap_cdf` -- together they give an exact finite-sample
concentration/uniformity test for directional data (see ``examples/notebooks``).
"""

from __future__ import annotations

import math
from fractions import Fraction

__all__ = [
    "smallest_enclosing_cap",
    "min_enclosing_cap_cdf",
    "coverage_probability",
    "wendel_noncoverage_probability",
    "hemisphere_coverage_probability",
]


def smallest_enclosing_cap(points, *, iters: int = 20000, tol: float = 1e-13):
    r"""Smallest geodesic cap containing the unit vectors ``points`` (the observed
    statistic :math:`R_n` whose null CDF is :func:`min_enclosing_cap_cdf`).

    Returns ``(center, radius)``: a unit vector ``center`` and the angular
    ``radius`` (radians) of the smallest cap that contains every row of ``points``.

    The smallest enclosing cap is dual to the point of the points' convex hull
    closest to the origin: if :math:`p^\*=\arg\min_{x\in\mathrm{conv}(P)}\lVert
    x\rVert`, then :math:`\cos R=\lVert p^\*\rVert` and the cap centre is
    :math:`p^\*/\lVert p^\*\rVert` (a minimax/Gilbert duality). This is **exact**
    whenever the points lie in some open hemisphere (equivalently :math:`R<\pi/2`),
    which is exactly the concentrated regime in which a small :math:`R` is evidence
    against uniformity. ``p^\*`` is found by the Frank--Wolfe (Gilbert) algorithm,
    using only NumPy.

    If the points are *not* contained in any hemisphere the origin lies in their
    convex hull, no cap of radius :math:`<\pi/2` encloses them, and the function
    returns ``radius = pi/2`` (a sharp lower bound; such a sample is, in particular,
    not cap-concentrated).
    """
    import numpy as np

    P = np.asarray(points, dtype=float)
    if P.ndim != 2 or P.shape[0] < 1:
        raise ValueError("points must be an (n, d) array with n >= 1")
    P = P / np.linalg.norm(P, axis=1, keepdims=True)
    if P.shape[0] == 1:
        return P[0].copy(), 0.0

    # Frank--Wolfe / Gilbert: closest point of conv(P) to the origin.
    x = P.mean(axis=0)
    for _ in range(iters):
        i = int(np.argmin(P @ x))            # support point most opposed to x
        s = P[i]
        diff = s - x
        dd = float(diff @ diff)
        if dd < tol:
            break
        g = -float(x @ diff) / dd            # exact line-search step in [0, 1]
        g = 0.0 if g < 0.0 else 1.0 if g > 1.0 else g
        if g < tol:
            break
        x = x + g * diff
    norm = float(np.sqrt(x @ x))
    if norm > 1e-9:
        center = x / norm
        radius = float(np.arccos(np.clip(P @ center, -1.0, 1.0)).max())
        if radius < math.pi / 2.0:           # points lie in an open hemisphere: exact
            return center, radius
    # origin in (or on) the hull: no cap of radius < pi/2 encloses the points, so
    # R = pi/2 is sharp; the optimal centre is under-determined here. Return the
    # (best-effort) mean direction and the exact radius pi/2.
    mean = P.mean(axis=0)
    mnorm = float(np.sqrt(mean @ mean))
    center = mean / mnorm if mnorm > 1e-12 else np.zeros(P.shape[1])
    return center, math.pi / 2.0


def _cdf_closed_form(n, beta, dim):
    """Closed-form convex smallest-cap CDF where one exists, else None."""
    if beta <= 0.0:
        return 0.0
    if beta >= math.pi / 2.0:
        beta = math.pi / 2.0
    if dim == 2:
        p = math.sin(beta / 2.0) ** 2
        return n * n * p ** (n - 1) - (n * n + n - 2) * p ** n
    if dim == 3 and n == 3:
        s = math.sin(beta)
        return (
            12 * beta ** 2 - 6 * beta * math.sin(4 * beta)
            + (math.pi ** 2 + 48) * s ** 6 - 60 * s ** 4 + 12 * s ** 2
        ) / (4 * math.pi ** 2)
    return None


def min_enclosing_cap_cdf(n: int, beta: float, dim: int = 2, *, method: str = "auto",
                          trials: int = 20000, seed: int = 0, n_probe: int = 40000) -> float:
    r"""CDF :math:`\Pr(R_n\le\beta)` of the smallest-enclosing-cap angular radius of
    ``n`` i.i.d. uniform points on :math:`S^{\mathrm{dim}}`.

    Closed form where one is known -- :math:`S^2` (the two-term law
    :math:`N^2 p^{N-1}-(N^2{+}N{-}2)p^N`, :math:`p=\sin^2\tfrac\beta2`) and the
    :math:`S^3,\ n=3` case -- otherwise Monte-Carlo. ``method`` is ``"auto"``,
    ``"exact"`` (raises if no closed form), or ``"mc"``.

    **Validity range.** The closed form is exact only on the *convex* range
    :math:`0\le\beta\le\pi/2` (the smallest enclosing cap is convex there;
    :math:`\Pr(R_n\le\pi/2)` equals Wendel's hemisphere probability). For
    :math:`\beta>\pi/2` the cap is non-convex and no elementary closed form is
    known, so ``method`` ``"auto"``/``"exact"`` **clamp** to the value at
    :math:`\pi/2` -- a conservative *lower* bound on the true CDF, never an
    over-estimate. This is exactly the regime that matters for a concentration
    test (a *small* :math:`R_n` is the evidence against uniformity, and all small
    radii lie below :math:`\pi/2`); pass ``method="mc"`` for an honest estimate
    of the CDF at :math:`\beta>\pi/2`.
    """

    if n < 1:
        raise ValueError("need n >= 1")
    if method in ("auto", "exact"):
        cf = _cdf_closed_form(n, beta, dim)
        if cf is not None:
            return cf
        if method == "exact":
            raise ValueError(f"no closed form for n={n}, dim={dim}; use method='mc'")
    # Monte-Carlo
    import numpy as np

    from .simulate import min_enclosing_cap_radius_mc, sample_uniform_sphere
    if beta <= 0.0:
        return 0.0
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(trials):
        P = sample_uniform_sphere(n, dim, rng)
        hits += int(min_enclosing_cap_radius_mc(P, n_probe=n_probe, rng=rng) <= beta)
    return hits / trials


def coverage_probability(n: int, alpha: float, dim: int = 2, *, method: str = "auto",
                         trials: int = 5000, seed: int = 0, n_probe: int = 20000) -> float:
    r"""Probability that ``n`` i.i.d. uniform caps of angular radius ``alpha`` cover
    :math:`S^{\mathrm{dim}}`.

    By duality, coverage fails iff :math:`R_n\le\pi-\alpha`, so on :math:`S^2` with
    :math:`\alpha\ge\pi/2` this is the exact closed form
    :math:`1-\Pr(R_n\le\pi-\alpha)`. Otherwise (small caps, or :math:`\mathrm{dim}\ge3`)
    it is Monte-Carlo. ``method`` is ``"auto"``, ``"exact"``, or ``"mc"``.
    """

    if method in ("auto", "exact"):
        if dim == 2 and alpha >= math.pi / 2.0:
            return 1.0 - _cdf_closed_form(n, math.pi - alpha, 2)
        if method == "exact":
            raise ValueError("closed form only for dim=2, alpha>=pi/2; use method='mc'")
    import numpy as np

    from .simulate import coverage_probability_mc
    return coverage_probability_mc(n, alpha, dim=dim, trials=trials,
                                   rng=np.random.default_rng(seed), n_probe=n_probe)


def wendel_noncoverage_probability(n: int, dim: int) -> Fraction:
    r"""Wendel's exact probability that ``n`` i.i.d. uniform points on
    :math:`S^{\mathrm{dim}}` all lie in some hemisphere (equivalently hemispherical
    caps fail to cover): :math:`2^{-(n-1)}\sum_{k=0}^{\mathrm{dim}}\binom{n-1}{k}`.
    Exact :class:`fractions.Fraction`, every dimension.
    """

    if n < 1 or dim < 1:
        raise ValueError("need n >= 1, dim >= 1")
    return Fraction(sum(math.comb(n - 1, k) for k in range(dim + 1)), 2 ** (n - 1))


def hemisphere_coverage_probability(n: int, dim: int) -> Fraction:
    """Exact probability that hemispherical caps of ``n`` uniform points cover
    :math:`S^{\\mathrm{dim}}` -- the complement of Wendel's event, every dimension."""

    return max(Fraction(0), Fraction(1) - wendel_noncoverage_probability(n, dim))
