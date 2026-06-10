r"""spherecover -- finite-sample formulas for random spherical cap coverage.

Place ``N`` i.i.d. uniform points on the sphere :math:`S^m` and centre a geodesic cap
of angular radius :math:`\alpha` at each. ``spherecover`` computes finite-sample
coverage quantities, organised by the duality

    coverage fails  <=>  the centres fit in a cap of radius :math:`\pi-\alpha`
                    <=>  smallest enclosing cap radius :math:`R_N \le \pi-\alpha`.

Two regimes, split at the hemisphere:

* **Convex / large cap** (:math:`\alpha\ge\pi/2`): closed-form coverage probability
  (Wendel; Gilbert; Burgisser--Cucker--Lotz). See :mod:`spherecover.convex`.
* **Small cap** (:math:`\alpha<\pi/2`): exact finite empty-circumcap inclusion--
  exclusion with certified Bonferroni brackets and a closed-form leading term in
  every dimension. See :mod:`spherecover.smallcap`.

Supporting pieces: :mod:`spherecover.circumradius` (the density driving the leading
term), :mod:`spherecover.euler` (the telescoping Euler envelope and Poisson/Gumbel
limit), :mod:`spherecover.geometry` (cap and lens areas),
:mod:`spherecover.hypergraph` (the inclusion--exclusion combinatorics), and
:mod:`spherecover.simulate` (numpy-only Monte-Carlo ground truth).

The core depends only on NumPy.
"""

from __future__ import annotations

from . import (
    circumradius,
    convex,
    euler,
    geometry,
    hypergraph,
    simulate,
    smallcap,
    symbolic,
)

# Convenience re-exports of the most-used entry points.
from .circumradius import circumradius_cdf, circumradius_density
from .convex import (
    coverage_probability,
    hemisphere_coverage_probability,
    min_enclosing_cap_cdf,
    smallest_enclosing_cap,
    wendel_noncoverage_probability,
)
from .euler import (
    cap_intersection_expected_euler,
    coverage_probability_poisson_approx,
    vacancy_expected_euler,
)
from .geometry import cap_area_fraction, spherical_lens_area_fraction
from .hypergraph import overlap_types, overlap_types_with_edges
from .simulate import (
    coverage_probability_mc,
    covering_radius,
    empty_cap_radii,
    empty_circumcap_count,
    empty_circumcap_counts,
    sample_uniform_sphere,
)
from .smallcap import (
    bonferroni_bounds,
    bonferroni_term,
    bonferroni_terms,
    bonferroni_terms_mc,
    expected_empty_circumcaps,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # submodules
    "circumradius",
    "convex",
    "euler",
    "geometry",
    "hypergraph",
    "simulate",
    "smallcap",
    "symbolic",
    # convex regime
    "smallest_enclosing_cap",
    "min_enclosing_cap_cdf",
    "coverage_probability",
    "wendel_noncoverage_probability",
    "hemisphere_coverage_probability",
    # small-cap regime
    "expected_empty_circumcaps",
    "bonferroni_term",
    "bonferroni_terms",
    "bonferroni_terms_mc",
    "bonferroni_bounds",
    # circumradius density
    "circumradius_density",
    "circumradius_cdf",
    # euler envelope
    "vacancy_expected_euler",
    "cap_intersection_expected_euler",
    "coverage_probability_poisson_approx",
    # geometry
    "cap_area_fraction",
    "spherical_lens_area_fraction",
    # hypergraph
    "overlap_types",
    "overlap_types_with_edges",
    # simulation
    "sample_uniform_sphere",
    "covering_radius",
    "empty_circumcap_count",
    "empty_circumcap_counts",
    "empty_cap_radii",
    "coverage_probability_mc",
]
