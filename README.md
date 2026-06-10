# spherecover

**Finite-sample formulas for random spherical cap coverage, in every dimension.**

Scatter `N` points uniformly at random on the sphere $S^m$ and put a geodesic cap of
angular radius $\alpha$ around each. Do the caps cover the sphere? `spherecover`
computes the finite-sample answer — exact closed forms where they exist, certified
two-sided bounds where they don't — together with the Monte-Carlo routines that
validate them.

The core depends only on **NumPy**.

```python
import math
import spherecover as sc

# Large caps (alpha >= 90 deg): exact closed form on S^2
sc.coverage_probability(n=8, alpha=math.radians(120), dim=2)  # -> 0.953...

# Small caps (alpha < 90 deg): certified two-sided bracket
lower, upper = sc.bonferroni_bounds(n=10, alpha=math.radians(72), order=2)
#  lower <= P(not covered) <= upper, with a fully computable width
```

## Why two regimes?

Everything turns on one duality:

> The caps fail to cover $S^m$ **iff** all `N` centres fit inside a single cap of
> radius $\pi-\alpha$ — equivalently, the *smallest enclosing cap* radius
> $R_N \le \pi-\alpha$.

The behaviour splits at the hemisphere, $\alpha = \pi/2$:

| Regime | Range | What's available | Status |
|---|---|---|---|
| **Convex / large cap** | $\alpha \ge \pi/2$ | Exact closed-form coverage probability | Classical (Wendel; Gilbert; Bürgisser–Cucker–Lotz) |
| **Small cap** | $\alpha < \pi/2$ | Exact finite inclusion–exclusion + Bonferroni brackets; closed-form leading term | Exact finite representation; numerical brackets report estimator error |

Above the hemisphere the uncovered region (when nonempty) is a single contractible
blob, so its **Euler characteristic equals the indicator of non-coverage** and an
elementary integral gives the probability. Below the hemisphere that identity breaks —
the uncovered region grows extra components and holes, and the same elementary formula
returns values *greater than 1*:

```python
# E[chi] is exact for large caps but NOT a probability for small caps:
sc.cap_intersection_expected_euler(4, math.radians(110))   # 1.18  (> 1 !)
```

That failure is exactly why the small-cap case is hard, and why this package gives a
*bracket* there instead of a single formula.

## Installation

```bash
pip install spherecover                 # core (NumPy only)
pip install "spherecover[sim]"          # + SciPy, for faster/high-dim Monte-Carlo
pip install "spherecover[symbolic]"     # + SymPy, for exact symbolic formulas
pip install "spherecover[examples]"     # + matplotlib, jupyter for the notebooks
```

Or from source:

```bash
git clone https://github.com/grantboquet/spherecover
cd spherecover
pip install -e ".[test,examples]"
pytest
```

## Development

Everything runs in an isolated virtualenv so nothing leaks in from the system
Python. The `Makefile` wraps the common steps:

```bash
make install      # build .venv and install the package with the dev toolchain
make test         # run the full pytest suite
make cov          # tests + coverage report
make lint         # ruff
make install-core # install ONLY numpy (+ pytest) to reproduce the core-only checks
make test-core    # run the suite against that minimal install
```

Prefer plain tools? `requirements.txt` pins the single core dependency and
`requirements-dev.txt` the full toolchain:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
pytest
```

**The numpy-only core is enforced, not just documented.** `tests/test_core_isolation.py`
blocks SciPy and SymPy at import time and re-imports the core from scratch, so a
test fails the moment any core module grows a hard optional dependency. CI runs
this two ways: a **core-only** job that installs *just* numpy and asserts SciPy/SymPy
are genuinely absent, and a **full** job across a Python 3.9–3.12 matrix with every
extra. `tox` reproduces the whole matrix locally (`tox`, `tox -e core`, `tox -e lint`).

| Optional extra | Adds | Used for |
|---|---|---|
| `[sim]` | SciPy | `O(n log n)` Voronoi Monte-Carlo (falls back to a numpy brute force without it) |
| `[symbolic]` | SymPy | exact symbolic formulas in `spherecover.symbolic` |
| `[examples]` | matplotlib, jupyter | the example notebooks and scripts |
| `[dev]` | all of the above + ruff, pytest-cov | the full contributor toolchain |

## What's inside

| Module | Contents |
|---|---|
| `spherecover.convex` | Large-cap coverage and the smallest-enclosing-cap law: the $S^2$ two-term law, Wendel's theorem (all dimensions, exact `Fraction`), the explicit $S^3$ law, the CDF `min_enclosing_cap_cdf`, and the exact statistic `smallest_enclosing_cap` |
| `spherecover.smallcap` | Empty-circumcap inclusion–exclusion: the **general term** `bonferroni_term(n, alpha, k, dim=...)` (any order $k$, any dimension), `bonferroni_terms`, and `bonferroni_bounds` |
| `spherecover.circumradius` | The circumradius density $f_R(r)\propto\sin^{m^2-1}r$ of $m{+}1$ uniform points — the engine behind $S_1$ |
| `spherecover.euler` | The Euler-characteristic envelope — the $S^2$ closed form and, in **any dimension**, the exact per-sample Čech-nerve Euler characteristic (Helly-accelerated: no geometric test above dimension $m$, batched otherwise) averaged by Monte-Carlo — plus the Poisson/Gumbel limit |
| `spherecover.geometry` | Spherical cap and lens (two-cap intersection) areas |
| `spherecover.hypergraph` | The combinatorics of the inclusion–exclusion (overlap types with edge structure, multiplicities) |
| `spherecover.simulate` | NumPy-only Monte-Carlo ground truth: exact $S^2$ covering radius, coverage probability |
| `spherecover.symbolic` | *(optional, SymPy)* exact symbolic versions of every closed form |

## A worked tour

```python
import math, numpy as np
import spherecover as sc

N, alpha = 12, math.radians(80)

# 1. Leading term = expected number of empty circumcaps = first-moment upper bound
S1 = sc.bonferroni_term(N, alpha, 1)

# 2. Second term from spherical lens areas (seeded, reproducible)
S2 = sc.bonferroni_term(N, alpha, 2, seed=0)

# 3. Certified bracket
lo, hi = sc.bonferroni_bounds(N, alpha, higher_terms=[S2])

# 4. Check against the Monte-Carlo truth (exact covering radius)
mc = 1 - sc.coverage_probability_mc(N, alpha, trials=5000, rng=np.random.default_rng(0))

print(f"bracket [{lo:.3f}, {hi:.3f}]  contains  P(not cover) ~ {mc:.3f}")
```

Everything is dimension-general — the same call works on any $S^m$:

```python
sc.bonferroni_term(n=9, alpha=math.radians(75), k=1, dim=3)   # leading term on S^3
sc.bonferroni_term(n=10, alpha=math.radians(70), k=2, dim=3)  # second term on S^3
```

## Every Bonferroni order, every dimension

One general entry point — order $k$ and dimension are both parameters:

```python
sc.bonferroni_term(n, alpha, k, dim=2)   # the k-th term S_k on S^dim
```

$S_1$ is closed form (all dimensions); on $S^2$ the higher terms use exact spherical
lens areas, and in higher dimensions a probe-membership estimate of the cap-union
measure. Defining tuples are grouped by isomorphism type ($1, 3, 12, 66, \dots$ types
for $k = 1, 2, 3, 4, \dots$). Build a bracket to any order in one call:

```python
lo, hi = sc.bonferroni_bounds(N=12, alpha=math.radians(80), order=4)   # auto S_1..S_4
sc.bonferroni_terms(12, math.radians(80), order=4)   # the raw [S1, S2, S3, S4]
```

The recommended estimator is **`bonferroni_terms_mc`**, which simulates the
empty-circumcap count $M$ directly and takes factorial moments
$S_k=\mathbb E\binom{M}{k}$. Because $M$ is computed *exactly* per sample (no per-type
Monte-Carlo), it is far lower variance and returns every order from one simulation.

For generic samples, the empty deep circumcaps are read from the spherical-Voronoi
vertices with circumradius $>\alpha$. On $S^2$, with SciPy installed, this gives an
$O(n\log n)$ route rather than the $O(n^{\,m+2})$ brute enumeration — ~20× faster at
$n=24$ and growing. In higher fixed dimensions the same Voronoi/convex-hull idea has
the usual dimension-dependent complexity, and brute enumeration remains the reference
path. The vertex radii also give *every* $\alpha$ and every order from one run via
`empty_cap_radii`.

```python
terms, ses = sc.bonferroni_terms_mc(12, math.radians(80), order=4, return_stderr=True)
#   e.g. S_3 to ~1.5% relative error, all four terms from a single run
lo, hi = sc.bonferroni_bounds(12, math.radians(80), order=2)   # uses it by default
```

Mathematically, exact terms satisfy the Bonferroni bracket
$S_1-S_2\le\Pr\le S_1$; reported numerical brackets inherit the standard error of the
estimated terms. The type-decomposition `bonferroni_term(n, alpha, k, dim=...)` remains
available for a single high-order term or very large $n$, with optimal stratified
allocation, a reported standard error (`return_stderr=True`), and auto-sizing to a
target precision (`target_rel_error=0.02`).

## Symbolic mode (optional)

With SymPy installed, `spherecover.symbolic` returns exact expressions you can
differentiate, expand, or LaTeX-print — and even *re-derives* the leading term:

```python
from spherecover import symbolic as sym
sym.min_enclosing_cap_cdf(N=4, dim=2)  # the S^2 law as a SymPy expression in beta
sym.circumradius_density(dim=3)        # exact density on S^3
sym.derive_leading_term(N=6)           # integrates the S_1 integrand -> closed form
```

## Applications

The same duality runs in reverse: a *small* smallest-enclosing cap is unlikely under
uniformity, so its closed-form CDF is an **exact finite-sample uniformity test** for
directional data — giving a real p-value even at tiny $N$, where large-sample tests
are unreliable. The CDF is exact in the concentration regime $R_N\le\pi/2$.

```python
import numpy as np, spherecover as sc

dirs = np.asarray(...)                              # (N, 3) unit vectors on S^2
center, R = sc.smallest_enclosing_cap(dirs)         # observed statistic R_N
p = sc.min_enclosing_cap_cdf(len(dirs), R, dim=2)   # exact p-value under uniformity
```

The [`examples/notebooks`](examples/notebooks) folder works four real cases end to end:

| Notebook | Application |
|---|---|
| `04_application_solar_system` | Are the 8 planets' orbital poles uniform, or coplanar by design? Exact $p\approx4.5\times10^{-20}$ on real NASA/JPL data. |
| `05_application_satellite_coverage` | How many satellites *certify* Earth coverage, from real constellation footprints. |
| `06_application_ml_sphere_covering` | Covering radius / nearest-anchor quantization error of random anchors (LSH, random features) and the curse of dimensionality. |
| `07_application_random_topology` | Expected Euler characteristic of random Čech complexes — a null model for persistent homology of directional data. |

## Relationship to the paper

This is the companion code for *Finite-sample formulas for random spherical cap
coverage in all dimensions*. Every analytic formula in the package is checked against
Monte-Carlo simulation in the test suite, and the example notebooks reproduce the
figures and tables. The convex-regime formulas are classical and cited as such; the
small-cap empty-circumcap expansion and Bonferroni machinery are the focus of this
package.

## Citing

If you use this software, please cite the paper (see `CITATION.cff`) and link this
repository.

## License

MIT — see [LICENSE](LICENSE).
