"""Small-cap certified Bonferroni brackets vs Monte-Carlo, across cap radius.

Computes S_1 (closed form) and S_2 (lens areas), forms the two-sided bracket
[S_1 - S_2, S_1] on the non-coverage probability, and overlays the Monte-Carlo
truth. Saves a PNG if matplotlib is present; always prints a table.

Run:  python bonferroni_brackets.py
"""

import math

import numpy as np

import spherecover as sc


def main(N=12, seed=0):
    rng = np.random.default_rng(seed)
    alphas_deg = [60, 65, 70, 75, 80, 85]
    rows = []
    for a_deg in alphas_deg:
        alpha = math.radians(a_deg)
        s1 = sc.bonferroni_term(N, alpha, 1)
        s2 = sc.bonferroni_term(N, alpha, 2, n_config=40000, seed=seed)
        lo, hi = sc.bonferroni_bounds(N, alpha, higher_terms=[s2])
        mc = 1 - sc.coverage_probability_mc(N, alpha, trials=6000, rng=rng)
        rows.append((a_deg, lo, mc, hi))

    print(f"N = {N}\n")
    print("alpha   lower (S1-S2)   MC P(¬cov)   upper (S1)")
    for a_deg, lo, mc, hi in rows:
        lo_s = f"{lo:.3f}" if lo is not None else "  -  "
        print(f"{a_deg:4d}      {lo_s:>9}      {mc:7.3f}     {min(1.0, hi):7.3f}")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(install matplotlib to also save a figure)")
        return

    a = [r[0] for r in rows]
    lo = [r[1] for r in rows]
    mc = [r[2] for r in rows]
    hi = [min(1.0, r[3]) for r in rows]
    plt.figure(figsize=(6, 4))
    plt.fill_between(a, lo, hi, alpha=0.25, label="Bonferroni bracket")
    plt.plot(a, mc, "ko-", label="Monte-Carlo P(not cover)")
    plt.xlabel("cap radius alpha (deg)")
    plt.ylabel("P(not cover)")
    plt.title(f"Certified small-cap bracket vs simulation, N={N}")
    plt.legend()
    plt.tight_layout()
    plt.savefig("bonferroni_brackets.png", dpi=130)
    print("\nsaved bonferroni_brackets.png")


if __name__ == "__main__":
    main()
