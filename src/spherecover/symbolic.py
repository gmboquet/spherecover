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
    * other dimensions: the Burgisser--Cucker--Lotz active-stratum integral via the
      duality :math:`\Pr(R_N\le\beta)=\Pr(\text{not cover at }\alpha=\pi-\beta)`,
      returned from :func:`bcl_noncoverage_probability` (a SymPy expression).
    """
    sp = _sp()
    s = symbols()
    beta = s["beta"] if beta is None else beta
    if dim == 2:
        Ns = s["N"] if N is None else _maybe_int(sp, N)
        p = sp.sin(beta / 2) ** 2
        return Ns**2 * p ** (Ns - 1) - (Ns**2 + Ns - 2) * p**Ns
    if dim == 3 and N == 3:
        return (
            12 * beta**2 - 6 * beta * sp.sin(4 * beta)
            + (sp.pi**2 + 48) * sp.sin(beta) ** 6
            - 60 * sp.sin(beta) ** 4 + 12 * sp.sin(beta) ** 2
        ) / (4 * sp.pi**2)
    return bcl_noncoverage_probability(N=N, m=dim, alpha=sp.pi - beta)


def leading_term(N=None, alpha=None, dim=2):
    r"""Leading Bonferroni term :math:`S_1` on :math:`S^{\mathrm{dim}}` as a SymPy
    expression. On :math:`S^2` this is the closed form
    :math:`2N(N-2)q^{N-1}-2(N-1)(N-2)q^N`, :math:`q=\cos^2(\alpha/2)`; in every other
    dimension it is the exact circumradius-density integral
    (:func:`bonferroni_term` with :math:`k=1`)."""
    sp = _sp()
    s = symbols()
    alpha = s["alpha"] if alpha is None else alpha
    if dim != 2:
        return bonferroni_term(n=N, k=1, dim=dim, alpha=alpha)
    Ns = s["N"] if N is None else _maybe_int(sp, N)
    q = sp.cos(alpha / 2) ** 2
    return 2 * Ns * (Ns - 2) * q ** (Ns - 1) - 2 * (Ns - 1) * (Ns - 2) * q**Ns


def vacancy_expected_euler(N=None, alpha=None, dim=2):
    r"""Euler envelope :math:`\mathbb E[\chi(V)]` on :math:`S^{\mathrm{dim}}`.

    On :math:`S^2` it is the closed form
    :math:`(1-a)^{N-1}[N^2a-(N-2)(1-a)]`, :math:`a=\sin^2(\alpha/2)`. For
    :math:`\mathrm{dim}\ge3` it returns the active-stratum telescope

    .. math::
        \chi(S^m)-(-1)^m\Big[N+\sum_{j=1}^{m}(-1)^j\binom N{j+1}C(m,j)
        \int_{\cos\alpha}^1 t^{m-j}(1-t^2)^{jm/2-1}(1-\lambda_m(t))^{N-j-1}\,dt\Big],

    as a SymPy expression with the integrals unevaluated and :math:`C(m,j)` from
    :func:`bcl_constant` (known constants are returned in closed form and the others
    as named symbols).
    """
    sp = _sp()
    s = symbols()
    alpha = s["alpha"] if alpha is None else alpha
    N = s["N"] if N is None else _maybe_int(sp, N)
    if dim == 2:
        a = sp.sin(alpha / 2) ** 2
        return (1 - a) ** (N - 1) * (N**2 * a - (N - 2) * (1 - a))
    m = dim
    t = s["t"]
    u = sp.Symbol("u", positive=True)
    c = sp.cos(alpha)
    W = sp.integrate(sp.sin(t) ** (m - 1), (t, 0, sp.pi))
    lam = sp.Integral(sp.sin(t) ** (m - 1), (t, 0, sp.acos(u))) / W
    inner = N + sum(
        (-1) ** j * sp.binomial(N, j + 1) * bcl_constant(m, j)
        * sp.Integral(u ** (m - j) * (1 - u ** 2) ** (sp.Rational(j * m, 2) - 1)
                      * (1 - lam) ** (N - j - 1), (u, c, 1))
        for j in range(1, m + 1)
    )
    chi_Sm = 1 + (-1) ** m
    return chi_Sm - (-1) ** m * inner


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
    SymPy object (every :math:`k`), returned as an exact unevaluated integral.

    For :math:`k=1` (every dimension) this returns the leading term as a SymPy
    expression of :class:`sympy.Integral` objects; ``.doit()`` evaluates it (on
    :math:`S^2` to the closed form :math:`2N(N-2)q^{N-1}-2(N-1)(N-2)q^N`).

    For :math:`k\ge2` it returns the **vertex-disjoint contribution** to :math:`S_k`
    as an exact :class:`sympy.Integral` over the :math:`k` circumradii and their
    pairwise centre distances, built from the circumradius density, the spherical lens
    area, and the angular emptiness factor :func:`angular_emptiness_factor`. This is the
    dominant contribution (multiplicity :math:`(N)_{kd}/((d!)^k k!)`, largest as
    :math:`N\to\infty`); the full :math:`S_k` adds shared-vertex contributions with the
    same multi-cap shape dependence. No collapse to the one-circumcap radius law is
    claimed here. The integral is left unevaluated; for numeric values use
    :func:`spherecover.smallcap.bonferroni_term`.
    """
    sp = _sp()
    if k < 1:
        raise ValueError("need k >= 1")
    s = symbols()
    r, t = s["r"], s["t"]
    alpha = s["alpha"] if alpha is None else alpha
    N = s["N"] if n is None else (sp.Integer(n) if isinstance(n, int) else n)
    m = dim
    d = m + 1
    pexp = m * m - 1
    Z = sp.integrate(sp.sin(t) ** pexp, (t, 0, sp.pi / 2))
    W = sp.integrate(sp.sin(t) ** (m - 1), (t, 0, sp.pi))

    if k == 1:
        fR = sp.sin(r) ** pexp / Z
        a = sp.Integral(sp.sin(t) ** (m - 1), (t, 0, r)) / W      # cap fraction
        minor = sp.Integral((1 - a) ** (N - d) * fR, (r, alpha, sp.pi / 2))
        major = sp.Integral(a ** (N - d) * fR, (r, 0, sp.pi / 2))
        return sp.binomial(N, d) * (minor + major)

    # k >= 2: vertex-disjoint contribution as an exact unevaluated integral
    rs = list(sp.symbols(f"r1:{k + 1}", positive=True))
    ds = {(i, j): sp.Symbol(f"d{i + 1}{j + 1}", positive=True)
          for i in range(k) for j in range(i + 1, k)}
    dist = lambda i, j: ds[(min(i, j), max(i, j))]
    fR = lambda rr: sp.sin(rr) ** pexp / Z
    rho = lambda dd: sp.sin(dd) ** (m - 1) / W
    if m == 2:
        capfrac = lambda rr: (1 - sp.cos(rr)) / 2

        def lens(ri, rj, dij):
            pi_ = sp.acos((sp.cos(rj) - sp.cos(dij) * sp.cos(ri)) / (sp.sin(dij) * sp.sin(ri)))
            pj_ = sp.acos((sp.cos(ri) - sp.cos(dij) * sp.cos(rj)) / (sp.sin(dij) * sp.sin(rj)))
            gam = sp.acos((sp.cos(dij) - sp.cos(ri) * sp.cos(rj)) / (sp.sin(ri) * sp.sin(rj)))
            return (2 * sp.pi - 2 * gam - 2 * pi_ * sp.cos(ri) - 2 * pj_ * sp.cos(rj)) / (4 * sp.pi)

        gfun = angular_emptiness_factor
    else:
        capfrac = lambda rr: sp.Integral(sp.sin(t) ** (m - 1), (t, 0, rr)) / W
        _Lens = sp.Function("mu_cap_intersection")
        lens = lambda ri, rj, dij: _Lens(ri, rj, dij)
        _G = sp.Function("g")
        gfun = lambda phi: _G(phi)

    mu = (sum(capfrac(ri) for ri in rs)
          - sum(lens(rs[i], rs[j], dist(i, j)) for (i, j) in ds))

    def phi(i, j):                       # half-angle of cap i cut on circle j
        ri, rj, dij = rs[i], rs[j], dist(i, j)
        return sp.acos((sp.cos(ri) - sp.cos(dij) * sp.cos(rj)) / (sp.sin(rj) * sp.sin(dij)))

    gprod = sp.Integer(1)
    for i in range(k):
        for j in range(k):
            if i != j:
                gprod *= gfun(phi(i, j))

    integrand = (gprod * (1 - mu) ** (N - k * d)
                 * sp.Mul(*[fR(ri) for ri in rs])
                 * sp.Mul(*[rho(ds[key]) for key in ds]))
    integ = integrand
    for ri in rs:
        integ = sp.Integral(integ, (ri, alpha, sp.pi / 2))
    for key in ds:
        integ = sp.Integral(integ, (ds[key], 0, sp.pi))
    mult = sp.ff(N, k * d) / (sp.factorial(d) ** k * sp.factorial(k))
    return mult * integ


def _sphere_area(sp, m):
    """Surface area of the unit sphere S^m as a SymPy expression."""
    return 2 * sp.pi ** sp.Rational(m + 1, 2) / sp.gamma(sp.Rational(m + 1, 2))


def bcl_constant(m, j):
    r"""The Burgisser--Cucker--Lotz active-stratum constant :math:`C(m,j)`. The first,
    :math:`C(m,1)=2^m\mathcal O_{m-1}/\mathcal O_m`, is returned in closed form, as are
    the known :math:`C(2,2)=\tfrac34` and :math:`C(3,1)=16/\pi`; the remaining intrinsic
    constants are returned as named SymPy symbols ``C_{m}_{j}``."""
    sp = _sp()
    if j == 1:
        return 2 ** m * _sphere_area(sp, m - 1) / _sphere_area(sp, m)
    known = {(2, 2): sp.Rational(3, 4)}
    if (m, j) in known:
        return known[(m, j)]
    return sp.Symbol(f"C_{m}_{j}", positive=True)


def bcl_noncoverage_probability(N=None, m=2, alpha=None):
    r"""The Burgisser--Cucker--Lotz active-stratum non-coverage law on :math:`S^m`,
    valid for :math:`\alpha\in[\pi/2,\pi]`, as a SymPy expression:

    .. math::
        \sum_{j=1}^{m}\binom N{j+1}C(m,j)\int_{\varepsilon}^{1}
        t^{m-j}(1-t^2)^{jm/2-1}\lambda_m(t)^{N-j-1}\,dt,\quad\varepsilon=\cos(\pi-\alpha),

    with :math:`\lambda_m` the cap-volume fraction and :math:`C(m,j)` from
    :func:`bcl_constant`. Returned with the integrals unevaluated.
    """
    sp = _sp()
    s = symbols()
    N = s["N"] if N is None else _maybe_int(sp, N)
    alpha = s["alpha"] if alpha is None else alpha
    t = s["t"]
    u = sp.Symbol("u", positive=True)
    eps = sp.cos(sp.pi - alpha)
    W = sp.integrate(sp.sin(t) ** (m - 1), (t, 0, sp.pi))
    lam = sp.Integral(sp.sin(t) ** (m - 1), (t, 0, sp.acos(u))) / W
    total = sp.Integer(0)
    for j in range(1, m + 1):
        integ = sp.Integral(u ** (m - j) * (1 - u ** 2) ** (sp.Rational(j * m, 2) - 1)
                            * lam ** (N - j - 1), (u, eps, 1))
        total += sp.binomial(N, j + 1) * bcl_constant(m, j) * integ
    return total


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
    elementary building block used in the Bonferroni terms; the *outer* integration
    over the circumradii and centre distance still retains multi-cap shape data and is
    left unevaluated here.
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
    if not isinstance(N, int):
        raise TypeError("derive_leading_term needs a concrete integer N")
    s = symbols()
    alpha = s["alpha"] if alpha is None else alpha
    r, t = s["r"], s["t"]
    d = dim + 1
    pexp = dim * dim - 1
    Z = sp.integrate(sp.sin(t) ** pexp, (t, 0, sp.pi / 2))
    dens = sp.sin(r) ** pexp / Z                              # circumradius density
    if dim != 2:
        # off S^2 the cap fraction is itself an integral, so the r-integral is not
        # elementary; return it unevaluated rather than forcing (and hanging) SymPy.
        return bonferroni_term(n=N, k=1, dim=dim, alpha=alpha)
    a = (1 - sp.cos(r)) / 2                                   # cap fraction on S^2
    minor = sp.integrate((1 - a) ** (N - d) * dens, (r, alpha, sp.pi / 2))
    major = sp.integrate(a ** (N - d) * dens, (r, 0, sp.pi / 2))
    return sp.simplify(sp.binomial(N, d) * (minor + major))
