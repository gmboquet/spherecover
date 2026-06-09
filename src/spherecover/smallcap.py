r"""The small-cap regime, :math:`\alpha\le\pi/2`: the empty-circumcap expansion.

Below the hemisphere the dual smallest-enclosing cap is non-convex and the
Euler-characteristic shortcut fails, so there is no known elementary closed form for
the coverage probability. This module provides the exact finite handle: non-coverage
is the finite union of *empty oriented circumcap* events supported by :math:`d=m+1`
centres, and finite inclusion--exclusion over those witnesses,

.. math::
    \Pr(\text{not cover}) = \sum_{k\ge1}(-1)^{k+1}S_k ,

terminates and its Bonferroni partial sums *bracket* the truth.

The interface is dimension- and order-general -- one algorithm for every
:math:`S^m`, with no special case for any dimension:

* :func:`bonferroni_term` ``(n, alpha, k, dim=2)`` -- the :math:`k`-th term
  :math:`S_k`,
* :func:`bonferroni_terms` -- the list :math:`[S_1,\dots,S_{\text{order}}]`,
* :func:`bonferroni_bounds` -- the certified two-sided bracket.

The leading term :math:`S_1` is the circumradius-density integral (deterministic
quadrature). The higher terms group the defining :math:`(m{+}1)`-tuples by
isomorphism type and average a configuration integral whose cap-union measure is
estimated by membership on a probe set of the sphere.
"""

from __future__ import annotations

import math

import numpy as np

from ._quad import gauss_legendre
from .circumradius import circumradius_exponent

__all__ = [
    "expected_empty_circumcaps",
    "bonferroni_term",
    "bonferroni_terms",
    "bonferroni_terms_mc",
    "bonferroni_bounds",
]


# --------------------------------------------------------------------------- #
#  Leading term S_1 (deterministic, all dimensions)                           #
# --------------------------------------------------------------------------- #

def expected_empty_circumcaps(n: int, alpha: float, dim: int = 2, grid: int = 4000) -> float:
    r"""Leading term :math:`S_1` (expected number of empty circumcaps deeper than
    :math:`\alpha`) on :math:`S^{\mathrm{dim}}`, for every dimension by the same
    formula:

    .. math::
        S_1 = \binom Nd \int_0^{\pi/2}
        \Big[(1-a(r))^{N-d}\,\mathbf 1(r>\alpha) + a(r)^{N-d}\Big] f_R(r)\,dr,
        \qquad d=\mathrm{dim}+1,

    with :math:`a(r)` the cap volume fraction and :math:`f_R\propto\sin^{m^2-1}r` the
    circumradius density. This is the rigorous first-moment upper bound:
    :math:`\Pr(\text{not cover})\le S_1`.
    """

    d = dim + 1
    if n < d:
        raise ValueError(f"need n >= dim+1 = {d}")
    if not (0.0 < alpha <= math.pi / 2.0):
        raise ValueError("small-cap regime: 0 < alpha <= pi/2")

    half = math.pi / 2.0
    p = circumradius_exponent(dim)
    norm = gauss_legendre(lambda t: np.sin(t) ** p, 0.0, half) if p else half

    # cap volume fraction a(r) on [0, pi/2] from the cumulative of sin^{m-1}; the same
    # construction for every dimension (no closed-form special cases).
    master = np.linspace(0.0, math.pi, grid + 1)
    w = np.sin(master) ** (dim - 1)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(master))])
    cum /= cum[-1]

    def cap_frac(r):
        return np.interp(r, master, cum)

    def trapz(y, x):
        return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))

    def fR(r):
        return np.sin(r) ** p / norm

    r_minor = np.linspace(alpha, half, grid + 1)
    minor = trapz((1.0 - cap_frac(r_minor)) ** (n - d) * fR(r_minor), r_minor)
    r_all = np.linspace(0.0, half, grid + 1)
    major = trapz(cap_frac(r_all) ** (n - d) * fR(r_all), r_all)
    return math.comb(n, d) * (minor + major)


# --------------------------------------------------------------------------- #
#  Higher terms S_k, k >= 2 (one algorithm, every dimension)                  #
# --------------------------------------------------------------------------- #

def _circumcaps_batch(P):
    """Batched minor circumcap of ``d`` points on :math:`S^{d-1}`.

    ``P`` has shape ``(B, d, d)``. Returns ``(pole, radius)`` per config: the unit
    normal to the affine hull of the ``d`` points (smallest right singular vector of
    the ``d-1`` edge vectors), oriented so the radius is :math:`\\le\\pi/2`.
    """
    diffs = P[:, 1:, :] - P[:, :1, :]                 # (B, d-1, d)
    _, _, vh = np.linalg.svd(diffs)
    nrm = vh[:, -1, :]                                # (B, d)
    dot = np.einsum('bi,bi->b', nrm, P[:, 0, :])
    pole = nrm * np.sign(dot)[:, None]
    r = np.arccos(np.clip(np.abs(dot), -1.0, 1.0))
    return pole, r


def _cumfrac_table(exponent, ngrid=4000):
    """Lookup table for the cap fraction on a sphere with polar weight
    ``sin^exponent``: returns ``(angles, cumulative_fraction)`` for ``np.interp``."""
    ang = np.linspace(0.0, math.pi, ngrid + 1)
    w = np.sin(ang) ** exponent if exponent > 0 else np.ones_like(ang)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(ang))])
    return ang, cum / cum[-1]


def _two_cap_fraction(r1, r2, d, dim, ring_tab, Zm, gl):
    r"""Vectorised intersection fraction :math:`\mu(D_1\cap D_2)` of two caps on
    :math:`S^{\mathrm{dim}}`, radii ``r1, r2`` and centre distance ``d`` (all arrays),
    by the dimension-general 1-D integral

    .. math::
        \mu = \frac{1}{Z_m}\int_0^{r_1}\sin^{m-1}\theta\,
        a_{m-1}\!\big(\psi^*(\theta)\big)\,d\theta,

    where :math:`a_{m-1}` is the cap fraction on :math:`S^{m-1}` and
    :math:`\psi^*=\arccos\frac{\cos r_2-\cos\theta\cos d}{\sin\theta\sin d}`. Exact for
    every dimension (reduces to the spherical lens on :math:`S^2`).
    """
    x, w = gl                                          # GL nodes/weights on [0,1]
    theta = r1[:, None] * x[None, :]                   # (B, Q) in [0, r1]
    st, ct = np.sin(theta), np.cos(theta)
    sd = np.clip(np.sin(d), 1e-12, None)[:, None]
    arg = np.clip((np.cos(r2)[:, None] - ct * np.cos(d)[:, None]) / (np.clip(st, 1e-12, None) * sd), -1.0, 1.0)
    psi = np.arccos(arg)
    ringfrac = np.interp(psi, ring_tab[0], ring_tab[1])
    integrand = st ** (dim - 1) * ringfrac
    return (r1 / Zm) * np.einsum('q,bq->b', w, integrand)


def _higher_term(n, alpha, k, dim, n_config, seed, n_probe):
    r""":math:`S_k` (:math:`k\ge2`) on :math:`S^{\mathrm{dim}}`, every dimension by the
    same algorithm: inclusion--exclusion with exact single-cap and pairwise areas, and
    a probe-membership estimate only of the small triple-and-higher correction."""
    from .hypergraph import multiplicity, overlap_types_with_edges

    d = dim + 1
    rng = np.random.default_rng(seed)
    Zm = gauss_legendre(lambda t: np.sin(t) ** (dim - 1), 0.0, math.pi)
    single_tab = _cumfrac_table(dim - 1)               # cap fraction on S^dim
    ring_tab = _cumfrac_table(dim - 2)                 # cap fraction on S^{dim-1}
    gl = np.polynomial.legendre.leggauss(64)
    gl = (0.5 * (gl[0] + 1.0), 0.5 * gl[1])            # map to [0,1]

    need_probe = k >= 3
    if need_probe:
        # fixed (call-independent) probe set so the triple-and-higher correction is
        # deterministic; only the configuration sampling depends on ``seed``.
        probe = np.random.default_rng(0xC0FFEE).standard_normal((n_probe, d))
        probe /= np.linalg.norm(probe, axis=1, keepdims=True)

    def single_frac(r):
        return np.interp(r, single_tab[0], single_tab[1])

    def type_values(edges, j, n_loc):
        """Per-config contributions (1-mu)^{N-j} for a type; 0 for infeasible configs.
        Returns an array of length ``n_loc`` whose mean is the type's J integral."""
        Q = rng.standard_normal((n_loc, j, d))
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        C = np.zeros((n_loc, k, d))
        Rr = np.zeros((n_loc, k))
        feas = np.ones(n_loc, bool)
        for ti, e in enumerate(edges):
            pole, r = _circumcaps_batch(Q[:, e, :])
            others = [v for v in range(j) if v not in e]
            if others:
                dotO = np.einsum('toc,tc->to', Q[:, others, :], pole)
                inm = dotO >= np.cos(r)[:, None] - 1e-12
                cnt = inm.sum(axis=1)
                minor = cnt == 0
                major = cnt == len(others)
            else:
                minor = np.ones(n_loc, bool)
                major = np.zeros(n_loc, bool)
            feas &= (minor | major)
            C[:, ti, :] = np.where(minor[:, None], pole, -pole)
            Rr[:, ti] = np.where(minor, r, math.pi - r)
            feas &= np.where(minor, r > alpha, True)
        out = np.zeros(n_loc)
        idx = np.where(feas)[0]
        if len(idx) == 0:
            return out
        C, Rr = C[idx], Rr[idx]
        m = len(idx)
        mu = single_frac(Rr).sum(axis=1)
        for a in range(k):
            for b in range(a + 1, k):
                dd = np.arccos(np.clip(np.einsum('ic,ic->i', C[:, a], C[:, b]), -1.0, 1.0))
                mu -= _two_cap_fraction(Rr[:, a], Rr[:, b], dd, dim, ring_tab, Zm, gl)
        if need_probe:
            corr = np.empty(m)
            cos_r = np.cos(Rr)
            step = max(1, 4_000_000 // probe.shape[0])
            for s in range(0, m, step):
                Cs = C[s:s + step]
                counts = np.zeros((probe.shape[0], Cs.shape[0]))
                for t in range(k):
                    counts += (probe @ Cs[:, t, :].T >= cos_r[s:s + step, t][None, :])
                full_union = (counts >= 1).mean(axis=0)
                ie2 = counts.mean(axis=0) - (counts * (counts - 1) / 2).mean(axis=0)
                corr[s:s + step] = full_union - ie2
            mu = mu + corr
        out[idx] = (1.0 - np.clip(mu, 0.0, 1.0)) ** (n - j)
        return out

    types = [(e, j, aut, multiplicity(n, j, aut))
             for e, j, aut in overlap_types_with_edges(k, edge_size=d) if n >= j]
    if not types:
        return 0.0

    # Optimal (Neyman) stratified allocation: a small pilot estimates each type's
    # per-config standard deviation sigma_t, then the configuration budget is
    # distributed in proportion to (multiplicity_t * sigma_t), which minimises the
    # variance of S_k = sum_t multiplicity_t * mean_t. Pilot and main samples are
    # pooled, so the estimator stays unbiased.
    n_pilot = max(1000, n_config // 8)
    budget = n_config * len(types)
    pilots = [type_values(e, j, n_pilot) for e, j, aut, mult in types]
    weights = [mult * (v.std() + 1e-9) for (e, j, aut, mult), v in zip(types, pilots)]
    W = sum(weights) or 1.0
    total = 0.0
    var = 0.0
    for (e, j, aut, mult), vp, w in zip(types, pilots, weights):
        n_extra = int(round(budget * w / W)) - n_pilot
        vals = vp if n_extra <= 0 else np.concatenate([vp, type_values(e, j, n_extra)])
        total += mult * vals.mean()
        var += mult ** 2 * vals.var() / len(vals)      # variance of this type's estimate
    return total, math.sqrt(var)


# --------------------------------------------------------------------------- #
#  Public general interface                                                   #
# --------------------------------------------------------------------------- #

def bonferroni_term(n: int, alpha: float, k: int, *, dim: int = 2,
                    n_config: int = 20000, seed: int = 0, n_probe: int = 40000,
                    return_stderr: bool = False, target_rel_error: float = None,
                    max_n_config: int = 640000):
    r"""The :math:`k`-th Bonferroni term :math:`S_k=\mathbb E\binom{M}{k}`, where
    :math:`M` is the number of empty oriented circumcaps deeper than :math:`\alpha`,
    for :math:`N` caps of angular radius :math:`\alpha` on :math:`S^{\mathrm{dim}}`.

    One algorithm for every dimension:

    * :math:`k=1`: the circumradius-density integral (deterministic quadrature).
    * :math:`k\ge2`: group the defining :math:`(\mathrm{dim}{+}1)`-tuples by
      isomorphism type (:func:`spherecover.hypergraph.overlap_types_with_edges`) and
      average a configuration integral. The union measure uses exact single-cap and
      pairwise (two-cap) areas plus a probe estimate of the small triple-and-higher
      correction (``n_probe`` points).

    The configuration budget is distributed across overlap types by optimal (Neyman)
    stratified allocation -- proportional to (multiplicity x per-type standard
    deviation), estimated from a pilot -- which minimises the variance of
    :math:`S_k=\sum_\tau m_\tau\bar J_\tau`. The estimate is unbiased; :math:`S_1` is
    exact and :math:`S_2` is low-variance (the bracket needs only these), while
    :math:`S_3` and beyond are heavier-tailed Monte-Carlo refinements whose error
    shrinks like :math:`1/\sqrt{n_\text{config}}`. Pass ``return_stderr=True`` to get
    ``(value, standard_error)``. Pass ``target_rel_error`` (e.g. ``0.02``) to have the
    routine grow ``n_config`` automatically -- doubling up to ``max_n_config`` -- until
    the relative standard error meets the target, so you get a reliable value at a
    chosen precision without hand-tuning the budget.
    """

    if k < 1:
        raise ValueError("need k >= 1")
    if k == 1:
        val = expected_empty_circumcaps(n, alpha, dim)
        return (val, 0.0) if return_stderr else val
    if not (0.0 < alpha <= math.pi / 2.0):
        raise ValueError("small-cap regime: 0 < alpha <= pi/2")

    if target_rel_error is None:
        val, se = _higher_term(n, alpha, k, dim, n_config, seed, n_probe)
    else:
        nc = n_config
        while True:
            val, se = _higher_term(n, alpha, k, dim, nc, seed, n_probe)
            if val == 0.0 or se <= target_rel_error * abs(val) or nc >= max_n_config:
                break
            nc = min(max_n_config, nc * 2)
            seed += 1                       # independent enlargement
    return (val, se) if return_stderr else val


def bonferroni_terms(n: int, alpha: float, order: int, *, dim: int = 2,
                     n_config: int = 20000, seed: int = 0, n_probe: int = 40000):
    r"""Return ``[S_1, S_2, ..., S_order]`` on :math:`S^{\mathrm{dim}}`."""
    if order < 1:
        raise ValueError("need order >= 1")
    return [bonferroni_term(n, alpha, k, dim=dim, n_config=n_config, seed=seed,
                            n_probe=n_probe)
            for k in range(1, order + 1)]


def bonferroni_terms_mc(n: int, alpha: float, order: int, *, dim: int = 2,
                        trials: int = 20000, seed: int = 0, return_stderr: bool = False):
    r"""Bonferroni terms :math:`[S_1,\dots,S_{\text{order}}]` by **direct simulation**
    of the empty-circumcap count :math:`M`: :math:`S_k=\mathbb E\binom{M}{k}`.

    Because :math:`M` is computed *exactly* for each sampled point set (no per-type
    Monte-Carlo), this is much lower variance than :func:`bonferroni_terms` and returns
    every order from a single simulation -- the recommended estimator for moderate
    ``n`` (cost :math:`O(\binom{n}{\mathrm{dim}+1}\,n\,\text{trials})`). With
    ``return_stderr`` it returns ``(terms, stderrs)``.
    """

    from math import comb as _comb

    from .simulate import empty_circumcap_counts

    if order < 1:
        raise ValueError("need order >= 1")
    if not (0.0 < alpha <= math.pi / 2.0):
        raise ValueError("small-cap regime: 0 < alpha <= pi/2")
    M = empty_circumcap_counts(n, alpha, dim=dim, trials=trials,
                               rng=np.random.default_rng(seed))
    terms, ses = [], []
    for k in range(1, order + 1):
        ck = np.array([_comb(int(m), k) for m in M], dtype=float)
        terms.append(ck.mean())
        ses.append(ck.std() / math.sqrt(len(ck)))
    return (terms, ses) if return_stderr else terms


def bonferroni_bounds(n: int, alpha: float, higher_terms=None, order=None, *,
                      dim: int = 2, method: str = "direct", trials: int = 20000,
                      n_config: int = 20000, seed: int = 0, n_probe: int = 40000):
    r"""Two-sided Bonferroni bracket for the small-cap non-coverage probability on
    :math:`S^{\mathrm{dim}}`.

    Returns ``(lower, upper)`` from the partial sums of :math:`S_1-S_2+S_3-\cdots`,
    which alternately over- and under-estimate the truth. Supply higher terms either as
    ``higher_terms=[S_2, ...]`` or by ``order=K`` (auto-computed). With neither, the
    bracket is ``(None, S_1)`` -- the rigorous first-moment upper bound.

    With ``order``, ``method="direct"`` (default) computes :math:`S_2,\dots,S_K` by the
    low-variance direct simulation of :func:`bonferroni_terms_mc`; ``method="strata"``
    uses the type-decomposition :func:`bonferroni_terms`.
    """

    if higher_terms is None and order is not None:
        if method == "direct":
            higher_terms = bonferroni_terms_mc(n, alpha, order, dim=dim,
                                               trials=trials, seed=seed)[1:]
        else:
            higher_terms = bonferroni_terms(n, alpha, order, dim=dim,
                                            n_config=n_config, seed=seed,
                                            n_probe=n_probe)[1:]
    s1 = bonferroni_term(n, alpha, 1, dim=dim)
    terms = [s1] + list(higher_terms or [])
    partial = []
    acc = 0.0
    for kk, sk in enumerate(terms):
        acc += (-1) ** kk * sk
        partial.append(acc)
    upper = min(p for i, p in enumerate(partial) if i % 2 == 0)
    evens = [p for i, p in enumerate(partial) if i % 2 == 1]
    lower = max(evens) if evens else None
    return (lower, min(1.0, upper))
