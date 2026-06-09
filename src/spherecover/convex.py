r"""The convex (large-cap) regime, :math:`\alpha\ge\pi/2`, and the smallest-enclosing
cap distribution.

Here the dual smallest-enclosing cap has radius :math:`\le\pi/2` and is convex, so the
coverage probability has a closed form -- but only on :math:`S^2` (and even spheres),
where it is the elementary two-term law (Wendel; Gilbert; Burgisser--Cucker--Lotz). In
general dimension the convex law is the BCL active-stratum integral, with no elementary
closed form, so the functions here fall back to Monte-Carlo.

Everything is exposed through dimension-general entry points; ``method="auto"`` uses
the closed form where one exists and Monte-Carlo otherwise.
"""

from __future__ import annotations

import math
from fractions import Fraction

__all__ = [
    "min_enclosing_cap_cdf",
    "coverage_probability",
    "wendel_noncoverage_probability",
    "hemisphere_coverage_probability",
]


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
    from .simulate import coverage_probability_mc
    import numpy as np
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
