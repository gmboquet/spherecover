r"""The Euler-characteristic envelope and the Poisson/Gumbel limit.

The expected Euler characteristic of the vacancy is a *valuation*, so its
inclusion--exclusion telescopes to closed form. That closed form, however, exists
only on :math:`S^2` (and even spheres), because it telescopes the two-term law
:func:`spherecover.convex.min_enclosing_cap_cdf`; in odd/general dimension the
envelope is the Burgisser--Cucker--Lotz active-stratum integral, with no elementary
closed form, so these functions raise for :math:`\mathrm{dim}\ne2` rather than return
an unstable numeric surrogate.
"""

from __future__ import annotations

import math

from .convex import min_enclosing_cap_cdf

__all__ = [
    "vacancy_expected_euler",
    "cap_intersection_expected_euler",
    "coverage_probability_poisson_approx",
]


def _require_s2(dim):
    if dim != 2:
        raise NotImplementedError(
            "the Euler-envelope closed form exists only on S^2 (it telescopes the "
            "two-term law). In general dimension it is the Burgisser--Cucker--Lotz "
            "active-stratum integral; a naive numeric version (alternating sum of "
            "binomials times Monte-Carlo CDFs) is unstable, so it is not provided."
        )


def vacancy_expected_euler(n: int, alpha: float, dim: int = 2) -> float:
    r"""Expected Euler characteristic of the vacancy :math:`V=S^{\mathrm{dim}}\setminus
    \bigcup`caps, for :math:`0<\alpha\le\pi/2`. Closed form on :math:`S^2`:

    .. math::
        \mathbb E[\chi(V)] = (1-a)^{N-1}\big[N^2 a - (N-2)(1-a)\big],\qquad
        a=\sin^2(\alpha/2).

    At :math:`a=\tfrac12` this is the Wendel non-coverage probability. For
    :math:`\alpha<\pi/2` it is the large-:math:`N` envelope, *not* the probability
    (it can exceed 1).
    """

    _require_s2(dim)
    if n < 1:
        raise ValueError("need n >= 1")
    if not (0.0 < alpha <= math.pi / 2.0):
        raise ValueError("convex regime: 0 < alpha <= pi/2")
    a = math.sin(alpha / 2.0) ** 2
    return (1 - a) ** (n - 1) * (n * n * a - (n - 2) * (1 - a))


def cap_intersection_expected_euler(n: int, beta: float, dim: int = 2) -> float:
    r"""Expected Euler characteristic of the intersection :math:`K=\bigcap` caps of
    radius ``beta`` on :math:`S^{\mathrm{dim}}` (exact, all ``beta``; closed form on
    :math:`S^2`).

    For :math:`\beta\le\pi/2` it equals :math:`\Pr(R_N\le\beta)`. For
    :math:`\beta>\pi/2` it is the analytic continuation and is **not** a probability --
    it can exceed 1 or be negative, which is exactly why finite-:math:`N` small-cap
    coverage has no elementary closed form.
    """

    _require_s2(dim)
    if beta <= math.pi / 2.0:
        return min_enclosing_cap_cdf(n, beta, dim=2)
    pd = (1 + math.cos(beta)) / 2.0
    s = sum(
        (-1) ** (k + 1) * math.comb(n, k) * (k * k * pd ** (k - 1) - (k * k + k - 2) * pd ** k)
        for k in range(1, n + 1)
    )
    return 2.0 - s


def coverage_probability_poisson_approx(n: int, alpha: float, dim: int = 2) -> float:
    r"""Large-:math:`N` Poisson/Gumbel approximation
    :math:`\Pr(\text{cover})\approx e^{-\mathbb E[\chi(V)]}` on :math:`S^2`.

    Asymptotic, not exact; for two-sided control use
    :func:`spherecover.smallcap.bonferroni_bounds`.
    """

    lam = vacancy_expected_euler(n, alpha, dim)
    return math.exp(-max(0.0, lam))
