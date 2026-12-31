# Parcel Locker Placement

Choosing four parcel lockers by walking distance instead of straight-line distance put 1,408 more simulated orders within a 500 m walk on a test set of 7,000.
<!-- portfolio-tech: Python, NumPy, Matplotlib -->

<!-- daily-project: 2026-12-31 -->

## Where should four lockers go?

Two streets can be 100 metres apart across a river. Five blocks north of the only bridge, walking from one bank to the other takes 1,100 metres. How much does that detour matter when choosing sites?

![Maps of the same simulated orders showing 64.3% coverage for straight-line planning and 84.4% for walking routes. Orange squares mark lockers and a dark line marks the bridge.](coverage.png)

## Results on the last 28 days

Each plan uses the same 18 candidate sites, four lockers and 500 m walking limit. Each order counts once if any chosen locker is within reach. The scoring rule always uses street distances with the bridge.

| Site selection rule | Test orders covered | Coverage |
| --- | ---: | ---: |
| Four sites with the highest individual walking coverage | 4,362 | 62.31% |
| Best combination using straight-line distance | 4,502 | 64.31% |
| Best combination using grid streets with unrestricted crossings | 5,167 | 73.81% |
| Add the site covering the most remaining orders at each step | 5,910 | 84.43% |
| Best combination using streets and the bridge | 5,910 | 84.43% |

The straight-line plan puts two lockers beside the river, where a circle reaches across the water. Accounting for street blocks alone adds 665 covered orders. Accounting for the bridge adds another 743 in this comparison. These differences depend on the order in which the assumptions change.

The greedy rule picked the same sites as exhaustive search here. A small counterexample in the tests shows why that shortcut can miss a better combination. Ranking each site separately concentrates all four lockers on the west bank and counts some of the same demand when ranking different sites.

**Sensitivity.** Keeping sites fixed, the bridge-aware plan covers 69.30% at 400 m and 92.24% at 600 m. The straight-line plan covers 51.30% and 73.24%, respectively. At 500 m, the bridge-aware plan's daily coverage ranges from 82.00% to 86.64% between the 10th and 90th percentiles. These describe daily variation within one simulation.

## Reproduce the analysis

Use Python 3.11 or later from this folder in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python analysis.py
python -m unittest -v
```

[analysis.py](analysis.py) regenerates [results.json](results.json) and the map. The JSON includes zero-based site coordinates, covered counts, daily percentiles and threshold comparisons. The origin is the southwest corner.

## Data and method

- **Synthetic data.** NumPy seed 73109 generates 250 order origins per day for 84 days. A 20 by 15 grid has 100 m blocks. The river runs between columns 9 and 10 with a single crossing at row 7. Sites lie at all combinations of columns 2, 6, 9, 10, 13 and 17 and rows 2, 7 and 12.
- **Demand.** Four Gaussian clusters with a spread of 2.1 blocks share 90% of the probability. Their daily weights come from a Dirichlet distribution with parameters (18, 14, 12, 11). Uniform background demand supplies the other 10%. Daily counts follow a multinomial draw. All assumptions are illustrative. No customer records are used.
- **Planning.** Only days 1–56 (14,000 orders) inform placement. For each exact rule, enumerate all 3,060 sets of four sites and maximize the sum of training orders in the union of their service areas. Break ties by site index. Freeze the layouts before scoring days 57–84.
- **Checks.** An independent breadth-first search verifies all 5,400 walking distances. Tests also cover duplicated reach, budget constraints, reproducibility, the greedy counterexample and held-out counts.

## Scope

This measures potential access. Actual collections depend on locker capacity, rent, accessibility, opening hours and customer preferences. The city has one bridge and a stable demand process. A deployment would need local pedestrian routes and order histories, plus a capacity check. The commercial context comes from [InPost's UK locker rollout announcement](https://inpost.co.uk/resources/asda-launches-inpost-lockers). The simulation is independent of that rollout.

AI assistance was used to design the simulation, write and test the Python analysis, prepare the explanation and generate the illustrations. Matplotlib renders the map directly from the simulated orders.

<!-- linkedin-date: 2026-12-31 -->
