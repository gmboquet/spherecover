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

Open with `jupyter lab` or `jupyter notebook`.
