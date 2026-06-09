"""Quickstart: random spherical cap coverage in both regimes.

Run:  python quickstart.py
"""

import math

import numpy as np

import spherecover as sc


def main():
    rng = np.random.default_rng(0)

    print("== Large-cap (convex) regime: exact closed form on S^2 ==")
    for alpha_deg in (100, 120, 140):
        alpha = math.radians(alpha_deg)
        exact = sc.coverage_probability(8, alpha, dim=2, method="exact")
        mc = sc.coverage_probability_mc(8, alpha, trials=4000, rng=rng)
        print(f"  N=8  alpha={alpha_deg:3d} deg   P(cover) exact={exact:.3f}  MC={mc:.3f}")

    print("\n== Wendel's theorem (hemisphere caps), exact in every dimension ==")
    for dim in (2, 3, 4):
        print(f"  S^{dim}  N=6  P(cover) = {sc.hemisphere_coverage_probability(6, dim)}")

    print("\n== Small-cap regime: certified two-sided bracket ==")
    N, alpha = 12, math.radians(80)
    S1 = sc.bonferroni_term(N, alpha, 1)              # k=1, dim=2 (closed form)
    S2 = sc.bonferroni_term(N, alpha, 2, seed=0)      # k=2
    lo, hi = sc.bonferroni_bounds(N, alpha, higher_terms=[S2])
    mc = 1 - sc.coverage_probability_mc(N, alpha, trials=5000, rng=rng)
    print(f"  N={N}  alpha=80 deg")
    print(f"    S_1 (first-moment bound) = {S1:.3f}")
    print(f"    bracket  [{lo:.3f}, {hi:.3f}]   contains   P(not cover) ~ {mc:.3f}")


if __name__ == "__main__":
    main()
