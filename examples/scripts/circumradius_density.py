"""The circumradius density f_R(r) ~ sin^{m^2-1}(r) of m+1 uniform points on S^m,
checked against simulation. Saves a PNG if matplotlib is present.

Run:  python circumradius_density.py
"""

import math

import numpy as np

import spherecover as sc


def simulate_circumradius(dim, trials, rng):
    """Minor circumradii of dim+1 uniform points on S^dim, by simulation."""
    radii = []
    for _ in range(trials):
        P = sc.sample_uniform_sphere(dim + 1, dim=dim, rng=rng)
        # circumcentre = unit normal direction of the affine hull; works for any dim
        A = P[1:] - P[0]
        # normal to the (dim)-point affine hull: null space of A (1-dim for dim+1 pts)
        _, _, vh = np.linalg.svd(A)
        nrm = vh[-1]
        h = abs(float(nrm @ P[0]))
        radii.append(math.acos(min(1.0, h)))
    return np.array(radii)


def main(seed=0):
    rng = np.random.default_rng(seed)
    print("Circumradius CDF P(R <= 0.8) : analytic vs simulation")
    for dim in (2, 3, 4):
        analytic = sc.circumradius_cdf(0.8, dim=dim)
        emp = float((simulate_circumradius(dim, 40000, rng) <= 0.8).mean())
        print(f"  S^{dim}:  analytic={analytic:.3f}   sim={emp:.3f}   "
              f"(density exponent m^2-1 = {dim*dim-1})")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(install matplotlib to also save a figure)")
        return

    r = np.linspace(0.01, math.pi / 2 - 0.01, 200)
    plt.figure(figsize=(6, 4))
    for dim in (2, 3, 4):
        f = [sc.circumradius_density(x, dim=dim) for x in r]
        plt.plot(np.degrees(r), f, label=f"S^{dim}  (sin^{dim*dim-1})")
    plt.xlabel("circumradius r (deg)")
    plt.ylabel("density f_R(r)")
    plt.title("Circumradius density of m+1 uniform points on S^m")
    plt.legend()
    plt.tight_layout()
    plt.savefig("circumradius_density.png", dpi=130)
    print("\nsaved circumradius_density.png")


if __name__ == "__main__":
    main()
