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
| **Small cap** | $\alpha < \pi/2$ | Exact finite inclusion–exclusion + certified Bonferroni brackets; closed-form leading term | No elementary closed form is known |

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

## What's inside

| Module | Contents |
|---|---|
| `spherecover.convex` | Large-cap coverage: the $S^2$ two-term law, Wendel's theorem (all dimensions, exact `Fraction`), the explicit $S^3$ law |
| `spherecover.smallcap` | Empty-circumcap inclusion–exclusion: the **general term** `bonferroni_term(n, alpha, k, dim=...)` (any order $k$, any dimension), `bonferroni_terms`, and `bonferroni_bounds` |
| `spherecover.circumradius` | The circumradius density $f_R(r)\propto\sin^{m^2-1}r$ of $m{+}1$ uniform points — the engine behind $S_1$ |
| `spherecover.euler` | The telescoping Euler-characteristic envelope and the Poisson/Gumbel limit |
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

The empty deep circumcaps are exactly the spherical-Voronoi vertices with circumradius
$>\alpha$, so with SciPy installed $M$ is read off the Voronoi diagram in $O(n\log n)$
rather than the $O(n^{\,m+2})$ brute enumeration — ~20× faster at $n=24$ and growing,
which means many more samples (hence lower variance) for the same compute. The vertex
radii also give *every* $\alpha$ and every order from one run via `empty_cap_radii`.

```python
terms, ses = sc.bonferroni_terms_mc(12, math.radians(80), order=4, return_stderr=True)
#   e.g. S_3 to ~1.5% relative error, all four terms from a single run
lo, hi = sc.bonferroni_bounds(12, math.radians(80), order=2)   # uses it by default
```

($S_1$ is exact and $S_2$ low-variance, so the bracket $S_1-S_2\le\Pr\le S_1$ is
reliable regardless.) The type-decomposition `bonferroni_term(n, alpha, k, dim=...)`
remains available for a single high-order term or very large $n$, with optimal
stratified allocation, a reported standard error (`return_stderr=True`), and
auto-sizing to a target precision (`target_rel_error=0.02`).

## Symbolic mode (optional)

With SymPy installed, `spherecover.symbolic` returns exact expressions you can
differentiate, expand, or LaTeX-print — and even *re-derives* the leading term:

```python
from spherecover import symbolic as sym
sym.min_enclosing_cap_cdf(N=4, dim=2)  # the S^2 law as a SymPy expression in beta
sym.circumradius_density(dim=3)        # exact density on S^3
sym.derive_leading_term(N=6)           # integrates the S_1 integrand -> closed form
```

## Relationship to the paper

This is the companion code for *Finite-sample formulas for random spherical cap
coverage in all dimensions*. Every analytic formula in the package is checked against
Monte-Carlo simulation in the test suite, and the example notebooks reproduce the
figures and tables. The convex-regime formulas are classical and cited as such; the
small-cap empty-circumcap expansion and its certified brackets are the contribution.

## Citing

If you use this software, please cite the paper (see `CITATION.cff`) and link this
repository.

## License

MIT — see [LICENSE](LICENSE).
