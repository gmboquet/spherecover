r"""Symbolic (SymPy) versions of the closed-form quantities.

Optional module: requires SymPy (``pip install "spherecover[symbolic]"``). Every
function returns an exact :mod:`sympy` expression rather than a float, so you can
differentiate, series-expand, simplify, or LaTeX-print the formulas. Numeric values
agree with the floating-point routines elsewhere in the package.

Canonical free symbols (all positive reals / positive integer ``N``):

* ``N``     -- number of points/caps
* ``beta``  -- smallest-enclosing-cap radius
* ``alpha`` -- cap radius
* ``r``     -- circumradius variable
* ``p``, ``q``, ``a`` -- the cap-area shorthands :math:`\sin^2(\beta/2)`,
  :math:`\cos^2(\alpha/2)`, :math:`\sin^2(\alpha/2)`

Pass an integer for ``N`` (or a value for the angle) to specialise; pass nothing to
keep things fully symbolic.
"""

from __future__ import annotations


def _sp():
    try:
        import sympy as sp
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "spherecover.symbolic requires SymPy. Install with "
            '`pip install "spherecover[symbolic]"`.'
        ) from exc
    return sp


def symbols():
    """Return the dict of canonical symbols used by this module."""
    sp = _sp()
    N = sp.Symbol("N", positive=True, integer=True)
    beta, alpha, r, t = sp.symbols("beta alpha r t", positive=True)
    return {"N": N, "beta": beta, "alpha": alpha, "r": r, "t": t}


def _maybe_int(sp, N):
    return sp.Integer(N) if isinstance(N, int) else N


def min_enclosing_cap_cdf(N=None, beta=None, dim=2):
    r"""Smallest-enclosing-cap CDF :math:`\Pr(R_N\le\beta)` on :math:`S^{\mathrm{dim}}`
    as a SymPy expression, where a closed form exists.

    * ``dim=2``: Theorem N, :math:`N^2 p^{N-1}-(N^2{+}N{-}2)p^N`,
      :math:`p=\sin^2(\beta/2)`.
    * ``dim=3, N=3``: the explicit law
      :math:`\frac1{4\pi^2}[12\beta^2-6\beta\sin4\beta+(\pi^2+48)\sin^6\beta-60\sin^4\beta+12\sin^2\beta]`.

    Other dimensions raise (the convex CDF is the BCL active-stratum integral there).
    """
    sp = _sp()
    s = symbols()
    beta = s["beta"] if beta is None else beta
    if dim == 2:
        N = s["N"] if N is None else _maybe_int(sp, N)
        p = sp.sin(beta / 2) ** 2
        return N**2 * p ** (N - 1) - (N**2 + N - 2) * p**N
    if dim == 3 and N == 3:
        return (
            12 * beta**2 - 6 * beta * sp.sin(4 * beta)
            + (sp.pi**2 + 48) * sp.sin(beta) ** 6
            - 60 * sp.sin(beta) ** 4 + 12 * sp.sin(beta) ** 2
        ) / (4 * sp.pi**2)
    raise NotImplementedError(
        f"no symbolic closed form for N={N}, dim={dim} (convex CDF is the BCL "
        "active-stratum integral for general dimension)."
    )


def leading_term(N=None, alpha=None, dim=2):
    r"""Closed-form leading Bonferroni term :math:`S_1` on :math:`S^{\mathrm{dim}}` as a
    SymPy expression. ``dim=2``:
    :math:`2N(N-2)q^{N-1}-2(N-1)(N-2)q^N`, :math:`q=\cos^2(\alpha/2)`. Other dimensions
    have no elementary closed form (use :func:`bonferroni_term` for the integral)."""
    sp = _sp()
    s = symbols()
    alpha = s["alpha"] if alpha is None else alpha
    if dim != 2:
        raise NotImplementedError(
            "closed-form S_1 is S^2-specific; use bonferroni_term(N, 1, dim=dim) for "
            "the general circumradius-density integral."
        )
    N = s["N"] if N is None else _maybe_int(sp, N)
    q = sp.cos(alpha / 2) ** 2
    return 2 * N * (N - 2) * q ** (N - 1) - 2 * (N - 1) * (N - 2) * q**N


def vacancy_expected_euler(N=None, alpha=None, dim=2):
    r"""Euler envelope :math:`\mathbb E[\chi(V)]=(1-a)^{N-1}[N^2a-(N-2)(1-a)]`,
    :math:`a=\sin^2(\alpha/2)`, on :math:`S^2` (closed form S^2-specific)."""
    sp = _sp()
    s = symbols()
    alpha = s["alpha"] if alpha is None else alpha
    if dim != 2:
        raise NotImplementedError(
            "the Euler-envelope closed form is S^2-specific (it telescopes Theorem N)."
        )
    N = s["N"] if N is None else _maybe_int(sp, N)
    a = sp.sin(alpha / 2) ** 2
    return (1 - a) ** (N - 1) * (N**2 * a - (N - 2) * (1 - a))


def circumradius_density(dim=2, r=None):
    r"""Circumradius density :math:`f_R(r)=\sin^{m^2-1}r/\!\int_0^{\pi/2}\sin^{m^2-1}t\,dt`
    on :math:`S^{\mathrm{dim}}`, as an exact SymPy expression."""
    sp = _sp()
    s = symbols()
    r = s["r"] if r is None else r
    t = s["t"]
    pexp = dim * dim - 1
    Z = sp.integrate(sp.sin(t) ** pexp, (t, 0, sp.pi / 2))
    return sp.sin(r) ** pexp / Z


def circumradius_cdf(dim=2, r=None):
    r"""Exact circumradius CDF :math:`\Pr(R\le r)` on :math:`S^{\mathrm{dim}}`."""
    sp = _sp()
    s = symbols()
    r = s["r"] if r is None else r
    t = s["t"]
    pexp = dim * dim - 1
    Z = sp.integrate(sp.sin(t) ** pexp, (t, 0, sp.pi / 2))
    return sp.simplify(sp.integrate(sp.sin(t) ** pexp, (t, 0, r)) / Z)


def spherical_lens_area_fraction():
    r"""Symbolic Gauss--Bonnet lens area as an expression in ``r1, r2, d`` (the two
    cap radii and the centre distance), valid in the transverse-overlap regime.
    Returns ``(expr, (r1, r2, d))``."""
    sp = _sp()
    r1, r2, d = sp.symbols("r1 r2 d", positive=True)
    phi1 = sp.acos((sp.cos(r2) - sp.cos(d) * sp.cos(r1)) / (sp.sin(d) * sp.sin(r1)))
    phi2 = sp.acos((sp.cos(r1) - sp.cos(d) * sp.cos(r2)) / (sp.sin(d) * sp.sin(r2)))
    gam = sp.acos((sp.cos(d) - sp.cos(r1) * sp.cos(r2)) / (sp.sin(r1) * sp.sin(r2)))
    area = 2 * sp.pi - 2 * gam - 2 * phi1 * sp.cos(r1) - 2 * phi2 * sp.cos(r2)
    return area / (4 * sp.pi), (r1, r2, d)


def bonferroni_term(n=None, k=1, dim=2, alpha=None):
    r"""The :math:`k`-th Bonferroni term :math:`S_k` on :math:`S^{\mathrm{dim}}` as a
    SymPy object.

    For :math:`k=1` (every dimension) this returns the exact leading term as a SymPy
    expression built from :class:`sympy.Integral` objects -- call ``.doit()`` to
    evaluate (on :math:`S^2` it returns the closed form
    :math:`2N(N-2)q^{N-1}-2(N-1)(N-2)q^N`). Pass an integer ``n`` to specialise, or
    ``n=None`` to keep ``N`` symbolic.

    For :math:`k\ge2` a symbolic object is not yet returned: after the (elementary)
    angular integration -- see :func:`angular_emptiness_factor` -- the remaining
    integral over the circumradii and centre distance is a product of lens-angle
    arccosines, which is dilogarithm-level rather than elementary. Use
    :func:`spherecover.smallcap.bonferroni_term` for numeric values.
    """
    sp = _sp()
    if k < 1:
        raise ValueError("need k >= 1")
    if k != 1:
        raise NotImplementedError(
            "symbolic.bonferroni_term currently returns objects only for k=1. "
            "For k>=2 the reduced integrand is dilogarithm-level (see "
            "angular_emptiness_factor for the exact elementary angular factor); use "
            "spherecover.smallcap.bonferroni_term(n, alpha, k, dim=dim) for values."
        )
    s = symbols()
    r, t = s["r"], s["t"]
    alpha = s["alpha"] if alpha is None else alpha
    N = s["N"] if n is None else (sp.Integer(n) if isinstance(n, int) else n)
    m = dim
    d = m + 1
    pexp = m * m - 1
    Z = sp.integrate(sp.sin(t) ** pexp, (t, 0, sp.pi / 2))
    fR = sp.sin(r) ** pexp / Z
    den = sp.integrate(sp.sin(t) ** (m - 1), (t, 0, sp.pi))   # same form, every dim
    a = sp.Integral(sp.sin(t) ** (m - 1), (t, 0, r)) / den    # cap fraction
    minor = sp.Integral((1 - a) ** (N - d) * fR, (r, alpha, sp.pi / 2))
    major = sp.Integral(a ** (N - d) * fR, (r, 0, sp.pi / 2))
    return sp.binomial(N, d) * (minor + major)


def angular_emptiness_factor(phi=None):
    r"""The exact angular factor :math:`g(\varphi)` in the small-cap expansion: the
    probability that all three boundary points of a circumcap fall outside another cap
    whose lens half-angle on this circle is :math:`\varphi`, under the
    Blaschke--Petkantschin :math:`|D|`-weighted angular law.

    Ordering the three angles removes the absolute value
    (:math:`D=4\sin\tfrac a2\sin\tfrac b2\sin\tfrac{a+b}2\ge0` on the ordered simplex),
    giving the closed form

    .. math::
        g(\varphi)=\frac{\pi^2-2\pi\varphi+\varphi^2
        +\tfrac12(\varphi-\pi)\sin 2\varphi+\cos 2\varphi-1}{\pi^2},

    with :math:`g(0)=1`. (Validated against Monte-Carlo to 3 digits.) This is the
    elementary building block of every Bonferroni term; the *outer* integration over
    the circumradii and centre distance involves products of lens-angle arccosines and
    is generally dilogarithm-level, not elementary.
    """
    sp = _sp()
    phi = sp.Symbol("varphi", positive=True) if phi is None else phi
    return (
        sp.pi**2 - 2 * sp.pi * phi + phi**2
        + (phi - sp.pi) * sp.sin(2 * phi) / 2
        + sp.cos(2 * phi) - 1
    ) / sp.pi**2


def derive_leading_term(N, alpha=None, dim=2):
    r"""Derive the closed form of :math:`S_1` on :math:`S^2` *symbolically* for a
    concrete integer ``N`` by integrating the empty-circumcap integrand

    .. math::
        S_1 = \binom N3 \int_0^{\pi/2}
        \big[(1-m)^{N-3}\mathbf 1(r>\alpha) + m^{N-3}\big]\,\tfrac32\sin^3 r\,dr,
        \quad m=\tfrac{1-\cos r}2,

    and returns the simplified result. It equals
    :func:`leading_term(N)` -- a symbolic check of the closed form.
    """
    sp = _sp()
    if dim != 2:
        raise NotImplementedError("symbolic S_1 derivation is implemented for S^2")
    if not isinstance(N, int):
        raise TypeError("derive_leading_term needs a concrete integer N")
    s = symbols()
    alpha = s["alpha"] if alpha is None else alpha
    r = s["r"]
    m = (1 - sp.cos(r)) / 2
    dens = sp.Rational(3, 2) * sp.sin(r) ** 3
    minor = sp.integrate((1 - m) ** (N - 3) * dens, (r, alpha, sp.pi / 2))
    major = sp.integrate(m ** (N - 3) * dens, (r, 0, sp.pi / 2))
    return sp.simplify(sp.binomial(N, 3) * (minor + major))
