# spherecover examples

Runnable examples and notebooks for [`spherecover`](../). Install the extras first:

```bash
pip install "spherecover[examples]"
```

## Scripts (`scripts/`)

Plain Python, run from anywhere:

```bash
python scripts/quickstart.py                 # both regimes in 20 lines
python scripts/euler_breakdown_table.py      # reproduces the paper's motivating table
python scripts/bonferroni_brackets.py        # certified small-cap brackets vs Monte-Carlo
python scripts/circumradius_density.py        # the density behind the leading term
```

The scripts print results to the terminal and have no plotting dependency. The two
that can draw a figure (`bonferroni_brackets.py`, `circumradius_density.py`) save a PNG
if `matplotlib` is installed and otherwise just print.

## Notebooks (`notebooks/`)

| Notebook | Topic |
|---|---|
| `01_quickstart.ipynb` | The duality, both regimes, validating against simulation |
| `02_bonferroni_brackets.ipynb` | The small-cap contribution: empty-circumcap expansion and certified brackets |
| `03_circumradius_and_euler.ipynb` | The circumradius density and the telescoping Euler envelope (and why it exceeds 1) |
| `04_application_solar_system.ipynb` | **Application** — an exact finite-sample uniformity test on real NASA/JPL data: are the 8 planets' orbital poles coplanar by chance? (p ≈ 4.5×10⁻²⁰) |
| `05_application_satellite_coverage.ipynb` | **Application** — real constellation altitudes → footprint caps → how many satellites to *certify* Earth coverage, and the price of random vs structured deployment |
| `06_application_ml_sphere_covering.ipynb` | **Application** — covering the unit sphere with random anchors (LSH / random features): covering radius vs N across dimensions, and the curse of dimensionality made quantitative |
| `07_application_random_topology.ipynb` | **Application** — the expected Euler characteristic of random Čech complexes on the sphere: an exact, simulation-free null model for persistent homology of directional data |

Open with `jupyter lab` or `jupyter notebook`.

The four `application` notebooks are the answer to "why would anyone care": each takes a
real (or real-world) question — solar-system coplanarity, satellite coverage, ML
embedding quantization, topological data analysis — and answers it with the package's
exact finite-sample formulas, validated against Monte-Carlo.
