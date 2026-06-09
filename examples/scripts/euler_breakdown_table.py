"""Reproduce the paper's motivating table: the elementary Euler-characteristic
formula is exact above the hemisphere but returns values > 1 below it.

Run:  python euler_breakdown_table.py
"""

import math

import numpy as np

import spherecover as sc


def main(trials=40000, seed=0):
    rng = np.random.default_rng(seed)
    N = 4
    alphas_deg = [60, 70, 80, 100, 110, 120]

    sim, euler = [], []
    for a_deg in alphas_deg:
        alpha = math.radians(a_deg)
        sim.append(1 - sc.coverage_probability_mc(N, alpha, trials=trials, rng=rng))
        # E[chi(vacancy)]: equals the convex formula below pi/2 via beta = pi - alpha
        beta = math.pi - alpha
        euler.append(sc.cap_intersection_expected_euler(N, beta))

    print(f"N = {N},  {trials} Monte-Carlo trials (exact covering radius)\n")
    head = "alpha (deg)      " + "".join(f"{a:8d}" for a in alphas_deg)
    print(head)
    print("simulated P(¬cov)" + "".join(f"{v:8.3f}" for v in sim))
    print("E[chi(vacancy)]  " + "".join(f"{v:8.3f}" for v in euler))
    print("\nAbove 90 deg the rows agree; below 90 deg E[chi] exceeds 1 -- "
          "not a probability.")


if __name__ == "__main__":
    main()
