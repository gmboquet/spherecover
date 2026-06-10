r"""Monte-Carlo reference computations (numpy only).

Ground-truth estimators for validating the analytic formulas. The covering radius and
empty-circumcap count are computed *exactly* on :math:`S^2` from empty circumscribed
caps (the same witnesses the analytic expansion uses) and extend to every dimension:
the empty-circumcap count by enumerating :math:`(m{+}1)`-subsets, the covering radius
by a probe approximation (exact route on :math:`S^2`).

The dimension is inferred from the point array's shape, so there is no per-dimension
special case in the public interface.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

__all__ = [
    "sample_uniform_sphere",
    "covering_radius",
    "empty_circumcap_count",
    "empty_circumcap_counts",
    "empty_cap_radii",
    "coverage_probability_mc",
    "min_enclosing_cap_radius_mc",
]


def sample_uniform_sphere(n: int, dim: int = 2, rng=None) -> np.ndarray:
    """``n`` i.i.d. uniform points on :math:`S^{\\mathrm{dim}}`, shape ``(n, dim+1)``."""

    rng = np.random.default_rng() if rng is None else rng
    v = rng.standard_normal((n, dim + 1))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _circumcap(P_sub):
    """Minor circumcap (pole, radius) of ``d`` points (rows of ``P_sub``) on
    :math:`S^{d-1}`: unit normal to their affine hull, oriented to radius <= pi/2."""
    diffs = P_sub[1:] - P_sub[0]                       # (d-1, d)
    _, sv, vh = np.linalg.svd(diffs)
    if sv[-1] < 1e-14 and len(sv) == diffs.shape[1] - 1:
        pass
    nrm = vh[-1]
    dot = float(nrm @ P_sub[0])
    if dot < 0:
        nrm, dot = -nrm, -dot
    return nrm, math.acos(max(-1.0, min(1.0, dot)))


def covering_radius(points: np.ndarray, *, method: str = "auto", n_probe: int = 200000,
                    rng=None) -> float:
    r"""Covering radius :math:`\max_x\min_i d(x, X_i)` of a point set on
    :math:`S^{\mathrm{dim}}` (dimension inferred from ``points``).

    On :math:`S^2` it is computed exactly from empty circumcircles (``method``
    ``"auto"``/``"exact"``); in higher dimensions (or ``method="probe"``) it is the
    probe approximation :math:`\max` over many random probe points of the distance to
    the nearest sample (an underestimate that tightens with ``n_probe``).
    """

    P = np.asarray(points, dtype=float)
    n, amb = P.shape
    dim = amb - 1
    if (method in ("auto", "exact")) and dim == 2:
        if n < 3:
            return math.pi
        best, eps = 0.0, 1e-12
        for i, j, k in combinations(range(n), 3):
            nrm = np.cross(P[j] - P[i], P[k] - P[i])
            nl = np.linalg.norm(nrm)
            if nl < 1e-14:
                continue
            nrm = nrm / nl
            for pole in (nrm, -nrm):
                r = math.acos(max(-1.0, min(1.0, float(np.dot(pole, P[i])))))
                inside = P @ pole >= math.cos(r) + eps
                inside[[i, j, k]] = False
                if not inside.any() and r > best:
                    best = r
        return best
    if method == "exact":
        raise ValueError("exact covering radius implemented only for S^2; use method='probe'")
    rng = np.random.default_rng() if rng is None else rng
    probe = rng.standard_normal((n_probe, amb))
    probe /= np.linalg.norm(probe, axis=1, keepdims=True)
    nearest = np.arccos(np.clip((probe @ P.T).max(axis=1), -1.0, 1.0))
    return float(nearest.max())


def empty_circumcap_count(points: np.ndarray, alpha: float) -> int:
    r"""Number of empty oriented circumcaps deeper than ``alpha`` on
    :math:`S^{\mathrm{dim}}` (dimension inferred) -- the integer random variable
    :math:`M` whose factorial moments are the Bonferroni terms
    (:math:`\mathbb E[M]=S_1`). Enumerates all :math:`(\mathrm{dim}{+}1)`-subsets."""

    P = np.asarray(points, dtype=float)
    n, amb = P.shape
    d = amb                                   # points per circumcap = dim+1 = amb
    count, eps = 0, 1e-12
    for sub in combinations(range(n), d):
        nrm, r0 = _circumcap(P[list(sub)])
        for pole, r in ((nrm, r0), (-nrm, math.pi - r0)):
            if r <= alpha:
                continue
            inside = P @ pole >= math.cos(r) + eps
            inside[list(sub)] = False
            if not inside.any():
                count += 1
    return count


def _counts_brute(P, alpha):
    """Empty-circumcap count per trial by enumerating all (dim+1)-subsets (batched
    SVD). ``P`` is ``(T, n, d)``. The O(C(n,d) n T) reference path."""
    trials, n, d = P.shape
    M = np.zeros(trials)
    eps = 1e-12
    for sub in combinations(range(n), d):
        Ps = P[:, sub, :]
        diffs = Ps[:, 1:, :] - Ps[:, :1, :]
        _, _, vh = np.linalg.svd(diffs)
        nrm = vh[:, -1, :]
        dot = np.einsum('tc,tc->t', nrm, Ps[:, 0, :])
        others = [v for v in range(n) if v not in sub]
        O = P[:, others, :]
        for sgn in (1.0, -1.0):
            pole = sgn * nrm
            r = np.arccos(np.clip(sgn * dot, -1.0, 1.0))
            inside = (np.einsum('tkc,tc->tk', O, pole) >= np.cos(r)[:, None] - eps).any(axis=1)
            M += (~inside) & (r > alpha)
    return M


def empty_cap_radii(n: int, dim: int = 2, trials: int = 20000, rng=None):
    r"""Return, for each of ``trials`` samples of ``n`` points on
    :math:`S^{\mathrm{dim}}`, the array of empty-circumcap angular radii -- the radii of
    the spherical-Voronoi vertices (each a deepest local hole). Requires SciPy.

    For generic samples, the empty deep circumcaps are these vertices, so the
    empty-circumcap count at any threshold is
    :math:`M(\alpha)=\#\{\rho_i>\alpha\}` and **every** :math:`\alpha` and every
    Bonferroni order follow from one simulation. On :math:`S^2` this is
    :math:`O(n\log n)` per sample; in higher fixed dimensions the complexity is the
    usual dimension-dependent convex-hull/Voronoi complexity (vs
    :math:`O(n^{\,\mathrm{dim}+2})` for the brute enumeration).
    """
    try:
        from scipy.spatial import SphericalVoronoi
    except ImportError as exc:  # pragma: no cover
        raise ImportError('empty_cap_radii needs SciPy; pip install "spherecover[sim]"') from exc
    rng = np.random.default_rng() if rng is None else rng
    out = []
    for _ in range(trials):
        P = sample_uniform_sphere(n, dim, rng)
        try:
            sv = SphericalVoronoi(P, radius=1.0)
            out.append(np.arccos(np.clip(sv.vertices @ P.T, -1.0, 1.0)).min(axis=1))
        except Exception:                                  # degenerate sample
            out.append(None)
    return out


def empty_circumcap_counts(n: int, alpha: float, dim: int = 2, trials: int = 20000,
                           rng=None, method: str = "auto") -> np.ndarray:
    r"""The empty-circumcap count :math:`M` (number of empty oriented circumcaps deeper
    than ``alpha``) for ``trials`` independent samples of ``n`` points on
    :math:`S^{\mathrm{dim}}`. Returns an integer array of length ``trials``; its
    factorial moments :math:`\mathbb E\binom{M}{k}` are the Bonferroni terms
    :math:`S_k`, computed exactly per sample.

    ``method``: ``"voronoi"`` reads :math:`M` off the spherical-Voronoi diagram
    (generically, the empty caps are the Voronoi vertices), enabling many more samples
    for the same budget; ``"brute"`` enumerates all
    :math:`\binom n{\mathrm{dim}+1}` candidate circumcaps; ``"auto"`` (default) uses
    Voronoi when SciPy is installed.
    """
    rng = np.random.default_rng() if rng is None else rng
    use_voro = method == "voronoi"
    if method == "auto":
        try:
            import scipy.spatial  # noqa: F401
            use_voro = True
        except ImportError:
            use_voro = False

    if use_voro:
        from scipy.spatial import SphericalVoronoi
        M = np.empty(trials)
        fallback = []
        for i in range(trials):
            P = sample_uniform_sphere(n, dim, rng)
            try:
                sv = SphericalVoronoi(P, radius=1.0)
                rho = np.arccos(np.clip(sv.vertices @ P.T, -1.0, 1.0)).min(axis=1)
                M[i] = (rho > alpha).sum()
            except Exception:                              # degenerate -> brute this one
                fallback.append(i)
                M[i] = _counts_brute(P[None, :, :], alpha)[0]
        return M

    d = dim + 1
    P = rng.standard_normal((trials, n, d))
    P /= np.linalg.norm(P, axis=2, keepdims=True)
    return _counts_brute(P, alpha)


def coverage_probability_mc(n: int, alpha: float, dim: int = 2, trials: int = 5000,
                            rng=None, n_probe: int = 20000) -> float:
    r"""Monte-Carlo estimate of :math:`\Pr(\text{cover})` for ``n`` caps of radius
    ``alpha`` on :math:`S^{\mathrm{dim}}`.

    On :math:`S^2` the per-trial test is exact (covering radius); in higher dimensions
    it is a probe test with ``n_probe`` points (approximate).
    """

    rng = np.random.default_rng() if rng is None else rng
    hits = 0
    ca = math.cos(alpha)
    for _ in range(trials):
        P = sample_uniform_sphere(n, dim, rng)
        if dim == 2:
            covered = covering_radius(P) <= alpha
        else:
            probe = rng.standard_normal((n_probe, dim + 1))
            probe /= np.linalg.norm(probe, axis=1, keepdims=True)
            covered = bool(((probe @ P.T).max(axis=1) >= ca).all())
        hits += int(covered)
    return hits / trials


def min_enclosing_cap_radius_mc(points: np.ndarray, n_probe: int = 40000, rng=None) -> float:
    r"""Approximate smallest-enclosing-cap radius :math:`R_N=\min_u\max_i
    \arccos\langle X_i,u\rangle` of a point set, any dimension, by probing directions
    (an upper bound that tightens with ``n_probe``)."""

    rng = np.random.default_rng() if rng is None else rng
    P = np.asarray(points, dtype=float)
    u = rng.standard_normal((n_probe, P.shape[1]))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    worst_cos = (P @ u.T).min(axis=0)
    return float(np.arccos(np.clip(worst_cos, -1.0, 1.0)).min())
