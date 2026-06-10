"""The core must depend on NumPy alone.

These tests *enforce* the package's headline claim: the analytic core imports and
computes with only NumPy present. We simulate the absence of SciPy and SymPy by
blocking their imports, re-importing the core from scratch, and exercising the
public API. If any core module grew a hard top-level dependency on an optional
library, these tests fail.
"""

import builtins
import importlib
import math
import sys

OPTIONAL = ("scipy", "sympy")

CORE_MODULES = [
    "spherecover",
    "spherecover.convex",
    "spherecover.smallcap",
    "spherecover.circumradius",
    "spherecover.euler",
    "spherecover.geometry",
    "spherecover.hypergraph",
    "spherecover.simulate",
]


def _block_optional(monkeypatch):
    """Make ``import scipy`` / ``import sympy`` raise, and evict any cached copies
    of the optional libs and of spherecover so re-imports run through the guard."""
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in OPTIONAL:
            raise ImportError(f"{name} blocked for the core-isolation test")
        return real_import(name, *args, **kwargs)

    for mod in list(sys.modules):
        if mod.split(".")[0] in ("spherecover",) + OPTIONAL:
            monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setattr(builtins, "__import__", guarded_import)


def test_core_modules_import_without_scipy_or_sympy(monkeypatch):
    _block_optional(monkeypatch)
    for mod in CORE_MODULES:
        importlib.import_module(mod)
    assert not any(m.split(".")[0] in OPTIONAL for m in sys.modules), (
        "a core module imported an optional dependency at load time"
    )


def test_core_api_computes_without_scipy_or_sympy(monkeypatch):
    _block_optional(monkeypatch)
    sc = importlib.import_module("spherecover")

    # large-cap closed form
    p = sc.coverage_probability(8, math.radians(120), 2)
    assert 0.0 < p < 1.0

    # leading Bonferroni term (closed-form integral, NumPy only)
    s1 = sc.bonferroni_term(12, math.radians(80), 1)
    assert s1 > 0.0

    # a certified bracket -- the small-cap Monte-Carlo falls back to the
    # NumPy-only brute estimator when SciPy's SphericalVoronoi is unavailable
    lo, hi = sc.bonferroni_bounds(10, math.radians(72), order=2)
    assert 0.0 <= lo <= hi <= 1.0

    # the Euler envelope nerve estimator is pure NumPy too
    env = sc.vacancy_expected_euler(8, math.radians(72), dim=2)
    assert math.isfinite(env)

    assert not any(m.split(".")[0] in OPTIONAL for m in sys.modules), (
        "exercising the core pulled in an optional dependency"
    )
