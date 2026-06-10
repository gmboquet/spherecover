import math

import pytest

sympy = pytest.importorskip("sympy")

import spherecover as sc
from spherecover import symbolic as sym


def test_theorem_n_symbolic_matches_numeric():
    s = sym.symbols()
    expr = sym.min_enclosing_cap_cdf(5)
    f = sympy.lambdify(s["beta"], expr, "math")
    for beta in (0.3, 0.7, 1.2, math.pi / 2):
        assert f(beta) == pytest.approx(sc.min_enclosing_cap_cdf(5, beta, dim=2))


def test_circumradius_density_s2_closed_form():
    s = sym.symbols()
    dens = sympy.simplify(sym.circumradius_density(2))
    assert sympy.simplify(dens - sympy.Rational(3, 2) * sympy.sin(s["r"]) ** 3) == 0


def test_circumradius_cdf_endpoints_symbolic():
    s = sym.symbols()
    cdf = sym.circumradius_cdf(2)
    assert sympy.simplify(cdf.subs(s["r"], sympy.pi / 2)) == 1
    assert sympy.simplify(cdf.subs(s["r"], 0)) == 0


def test_symbolic_S1_derivation_equals_closed_form():
    # SymPy can't always *prove* the half-angle identity, so verify numerically
    # at several points to high precision.
    s = sym.symbols()
    for N in (4, 6, 8):
        derived = sym.derive_leading_term(N)
        closed = sym.leading_term(N)
        fd = sympy.lambdify(s["alpha"], derived, "math")
        fc = sympy.lambdify(s["alpha"], closed, "math")
        for alpha in (0.4, 0.8, 1.2, 1.5):
            assert fd(alpha) == pytest.approx(fc(alpha), abs=1e-12)


def test_symbolic_bonferroni_term_k1_matches_numeric():
    import spherecover as sc
    s = sym.symbols()
    for N in (5, 8):
        expr = sym.bonferroni_term(N, k=1, dim=2).doit()
        f = sympy.lambdify(s["alpha"], expr, "math")
        for alpha in (0.5, 1.0, 1.4):
            # symbolic is exact; numeric k=1 is a quadrature (general all-dim integral)
            assert f(alpha) == pytest.approx(sc.bonferroni_term(N, alpha, 1), rel=2e-3)


def test_symbolic_bonferroni_term_k2_returns_integral():
    expr = sym.bonferroni_term(8, k=2, dim=2)
    assert isinstance(expr, sympy.Basic)
    assert expr.atoms(sympy.Integral)              # it is an (unevaluated) integral


def test_symbolic_bcl_law_returns_object_and_matches_s2():
    # BCL law is a SymPy expression; on S^2 (alpha>=pi/2) it must equal the convex
    # non-coverage probability 1 - Theorem N (dual beta = pi - alpha).
    s = sym.symbols()
    expr = sym.bcl_noncoverage_probability(N=5, m=2)
    assert isinstance(expr, sympy.Basic)
    pytest.importorskip("scipy")
    f = sympy.lambdify(s["alpha"], expr, "scipy")
    import spherecover as sc
    for adeg in (100, 130, 160):
        a = math.radians(adeg)
        assert float(f(a)) == pytest.approx(1 - sc.coverage_probability(5, a, dim=2, method="exact"), abs=2e-3)


def test_symbolic_euler_envelope_higher_dim_returns_object():
    expr = sym.vacancy_expected_euler(N=6, dim=3)
    assert isinstance(expr, sympy.Basic)
    assert expr.atoms(sympy.Integral)


def test_symbolic_matches_numeric_euler_and_s3():
    s = sym.symbols()
    fe = sympy.lambdify(s["alpha"], sym.vacancy_expected_euler(7), "math")
    assert fe(math.radians(50)) == pytest.approx(sc.vacancy_expected_euler(7, math.radians(50)))
    f3 = sympy.lambdify(s["beta"], sym.min_enclosing_cap_cdf(3, dim=3), "math")
    assert f3(math.radians(60)) == pytest.approx(sc.min_enclosing_cap_cdf(3, math.radians(60), dim=3))
