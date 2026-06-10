r"""The Euler-characteristic envelope and the Poisson/Gumbel limit.

The expected Euler characteristic of the vacancy is a *valuation*: on :math:`S^2` it
telescopes to the two-term closed form, and in **every** dimension it is computed
exactly per sample as the Euler characteristic of the spherical-Cech nerve of the caps
(a good cover for :math:`\alpha\le\pi/2`, so the nerve lemma applies) and averaged.
A :math:`k`-subset of caps has a common point iff their centres fit in a cap of radius
:math:`\alpha`, i.e. iff the closest point of the centres' convex hull to the origin
has norm :math:`\ge\cos\alpha` -- a dimension-general test. The per-sample Euler
characteristic is a bounded integer, so the Monte-Carlo average is stable.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "vacancy_expected_euler",
    "cap_intersection_expected_euler",
    "coverage_probability_poisson_approx",
]


# --------------------------------------------------------------------------- #
#  Cech nerve Euler characteristic of a union of caps (radius <= pi/2)         #
# --------------------------------------------------------------------------- #

def _min_norm_in_hull(C, iters=80, tol=1e-13):
    """Distance from the origin to the convex hull of the rows of ``C`` (Frank--Wolfe
    / Gilbert). Equals :math:`\\cos R` where ``R`` is the centres' smallest enclosing
    cap radius, so the caps have a common point iff this is :math:`\\ge\\cos\\alpha`."""
    x = C[0].copy()
    for _ in range(iters):
        i = int(np.argmin(C @ x))
        d = C[i] - x
        dd = float(d @ d)
        if dd < tol:
            break
        g = -float(x @ d) / dd
        g = 0.0 if g < 0.0 else 1.0 if g > 1.0 else g
        x = x + g * d
        if g < tol:
            break
    return float(np.sqrt(x @ x))


def _min_norm_in_hull_batch(C, iters=80):
    """Batched Frank--Wolfe: ``C`` has shape ``(B, s, d)``; returns the distance from
    the origin to each of the ``B`` convex hulls (one per candidate simplex)."""
    x = C[:, 0, :].copy()                                   # (B, d)
    for _ in range(iters):
        dots = np.einsum('bsd,bd->bs', C, x)
        i = np.argmin(dots, axis=1)
        s = C[np.arange(C.shape[0]), i]                     # (B, d) FW vertex
        diff = s - x
        dd = np.einsum('bd,bd->b', diff, diff)
        g = np.where(dd > 1e-15, -np.einsum('bd,bd->b', x, diff) / np.maximum(dd, 1e-300), 0.0)
        g = np.clip(g, 0.0, 1.0)
        x = x + g[:, None] * diff
    return np.sqrt(np.einsum('bd,bd->b', x, x))


def _cech_euler_characteristic(P, radius):
    r"""Euler characteristic of the union of geodesic caps of angular ``radius``
    (:math:`\le\pi/2`) centred at the rows of ``P``, via the Cech nerve.

    Two exact accelerations: the per-simplex emptiness tests are **batched**, and (for
    ``radius`` strictly below :math:`\pi/2`, where the caps lie in open hemispheres)
    **Helly's theorem** is used -- a subset's caps meet iff every :math:`(m{+}1)`-subset
    does -- so no geometric test is needed above dimension :math:`m`; higher simplices
    follow combinatorially.
    """
    n = len(P)
    m = P.shape[1] - 1
    cr = math.cos(radius)
    cos2 = math.cos(min(2.0 * radius, math.pi))
    helly = radius < math.pi / 2.0 - 1e-9
    G = P @ P.T
    adj = [set() for _ in range(n)]
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if G[i, j] >= cos2 - 1e-12:            # two caps meet iff centres within 2*radius
                adj[i].add(j)
                adj[j].add(i)
                edges.append(frozenset((i, j)))
    f = [n, len(edges)]                            # face counts by dimension
    simp = {1: set(edges)}
    k = 1
    while simp.get(k):
        dim_new = k + 1                            # dimension of simplices being built
        # generate candidates whose codim-1 faces are all present
        cands = []
        for S in simp[k]:
            for v in set.intersection(*[adj[w] for w in S]):
                if v in S:
                    continue
                T = frozenset(S | {v})
                if T not in simp.get(dim_new, set()) and all(
                        frozenset(T - {w}) in simp[k] for w in T):
                    simp.setdefault(dim_new, set()).add(T)
                    cands.append(T)
        if not cands:
            break
        if helly and dim_new > m:
            kept = cands                            # Helly: no geometric test needed
        else:
            arr = np.stack([P[sorted(T)] for T in cands])   # (B, dim_new+1, d)
            norms = _min_norm_in_hull_batch(arr)
            kept = [T for T, nm in zip(cands, norms) if nm >= cr - 1e-9]
        simp[dim_new] = set(kept)
        f.append(len(kept))
        k += 1
    return sum((-1) ** dim * cnt for dim, cnt in enumerate(f))


def _euler_envelope_mc(n, radius, dim, trials, seed):
    """Monte-Carlo E[chi(V)] = E[chi(S^m) - (-1)^m chi(union of radius-caps)]."""
    from .simulate import sample_uniform_sphere
    rng = np.random.default_rng(seed)
    chi_Sm = 1 + (-1) ** dim
    sgn = (-1) ** dim
    acc = 0.0
    for _ in range(trials):
        P = sample_uniform_sphere(n, dim, rng)
        acc += chi_Sm - sgn * _cech_euler_characteristic(P, radius)
    return acc / trials


# --------------------------------------------------------------------------- #
#  Public interface                                                           #
# --------------------------------------------------------------------------- #

def vacancy_expected_euler(n: int, alpha: float, dim: int = 2, *, method: str = "auto",
                           trials: int = 2000, seed: int = 0) -> float:
    r"""Expected Euler characteristic of the vacancy :math:`V=S^{\mathrm{dim}}\setminus
    \bigcup`caps, for :math:`0<\alpha\le\pi/2`, in **every** dimension.

    On :math:`S^2` (``method="auto"``) it is the closed form
    :math:`(1-a)^{N-1}[N^2a-(N-2)(1-a)]`, :math:`a=\sin^2(\alpha/2)`. In higher
    dimensions (or ``method="nerve"``) it is the Monte-Carlo average of the per-sample
    Cech-nerve Euler characteristic -- exact per sample and stable (``trials``, ``seed``
    control the estimate). For :math:`\alpha<\pi/2` this is the large-:math:`N`
    envelope, *not* the probability (it can exceed 1).
    """

    if n < 1:
        raise ValueError("need n >= 1")
    if not (0.0 < alpha <= math.pi / 2.0):
        raise ValueError("convex regime: 0 < alpha <= pi/2")
    if method == "auto" and dim == 2:
        a = math.sin(alpha / 2.0) ** 2
        return (1 - a) ** (n - 1) * (n * n * a - (n - 2) * (1 - a))
    return _euler_envelope_mc(n, alpha, dim, trials, seed)


def cap_intersection_expected_euler(n: int, beta: float, dim: int = 2, *,
                                    method: str = "auto", trials: int = 2000,
                                    seed: int = 0) -> float:
    r"""Expected Euler characteristic of the intersection :math:`K=\bigcap` caps of
    radius ``beta`` on :math:`S^{\mathrm{dim}}`, in every dimension.

    For :math:`\beta\le\pi/2` the intersection is convex, so :math:`\chi(K)` is the
    indicator of non-emptiness and :math:`\mathbb E[\chi(K)]=\Pr(R_N\le\beta)`. For
    :math:`\beta>\pi/2`, :math:`K` is the complement of the union of the antipodal caps
    of radius :math:`\pi-\beta\le\pi/2`, so
    :math:`\chi(K)=\chi(S^m)-(-1)^m\chi(\bigcup\text{antipodal caps})`; this can exceed
    1 or be negative (the Euler heuristic that fails below the hemisphere). On
    :math:`S^2` the closed form is used; otherwise a Cech-nerve Monte-Carlo average.
    """

    if method == "auto" and dim == 2:
        if beta <= math.pi / 2.0:
            a = math.sin(beta / 2.0) ** 2
            return n * n * a ** (n - 1) - (n * n + n - 2) * a ** n
        pd = (1 + math.cos(beta)) / 2.0
        s = sum(
            (-1) ** (k + 1) * math.comb(n, k) * (k * k * pd ** (k - 1) - (k * k + k - 2) * pd ** k)
            for k in range(1, n + 1)
        )
        return 2.0 - s

    from .simulate import sample_uniform_sphere
    rng = np.random.default_rng(seed)
    if beta <= math.pi / 2.0:
        cb = math.cos(beta)                         # chi(K) = 1[all N centres fit in cap beta]
        hits = sum(_min_norm_in_hull(sample_uniform_sphere(n, dim, rng)) >= cb - 1e-9
                   for _ in range(trials))
        return hits / trials
    delta = math.pi - beta                          # antipodal caps, convex
    chi_Sm = 1 + (-1) ** dim
    sgn = (-1) ** dim
    acc = 0.0
    for _ in range(trials):
        P = sample_uniform_sphere(n, dim, rng)
        acc += chi_Sm - sgn * _cech_euler_characteristic(-P, delta)
    return acc / trials


def coverage_probability_poisson_approx(n: int, alpha: float, dim: int = 2) -> float:
    r"""Large-:math:`N` Poisson/Gumbel approximation
    :math:`\Pr(\text{cover})\approx e^{-\mathbb E[\chi(V)]}`.

    Asymptotic, not exact; for two-sided control use
    :func:`spherecover.smallcap.bonferroni_bounds`.
    """

    lam = vacancy_expected_euler(n, alpha, dim)
    return math.exp(-max(0.0, lam))
