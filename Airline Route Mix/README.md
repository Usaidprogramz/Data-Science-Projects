# Airline Route Mix

Across 6,565 simulated flights, airline A trailed B by 6.26 percentage points on punctuality. Weighting both airlines by the same route mix put A ahead by 4.09 points.
<!-- portfolio-tech: Python, NumPy, Matplotlib -->

<!-- daily-project: 2027-01-01 -->

## Why does the ranking flip?

Imagine choosing a carrier for a travel team. Airline B has the better overall on-time rate, yet A leads on every route. The hub route has the lowest on-time rate for both airlines. It accounts for 59.35% of A's arrivals and only 14.51% of B's. This reversal is an example of Simpson's paradox.

| Fictional route | A on time / arrivals | A rate | B on time / arrivals | B rate | Combined traffic share |
|---|---:|---:|---:|---:|---:|
| Coastal | 478 / 506 | 94.47% | 1,633 / 1,799 | 90.77% | 35.11% |
| Inland | 776 / 899 | 86.32% | 690 / 859 | 80.33% | 26.78% |
| Hub | 1,451 / 2,051 | 70.75% | 305 / 451 | 67.63% | 38.11% |

![A trails on its own schedule but leads under both common schedules. Error bars show paired day bootstrap intervals.](results/comparison.png)

| Schedule | A | B | A minus B in percentage points | 95% interval |
|---|---:|---:|---:|---:|
| Each airline's own traffic | 78.27% | 84.53% | −6.26 | −8.20 to −4.41 |
| Combined traffic shares | 83.24% | 79.15% | +4.09 | +1.94 to +6.32 |
| One third per route | 83.84% | 79.58% | +4.27 | +2.21 to +6.37 |

The raw rate describes a random arrival from each airline's schedule. For the travel team, weight both airlines by the team's planned trips. If that itinerary is unknown, combined traffic gives a common reference. Here A leads on every route, so any shared mix of these three routes favors A.

## Calculation

1. Sum on-time arrivals and total arrivals across days for each carrier and route. Divide those totals to give every flight the same weight within its route. Reject missing route coverage or invalid counts.
2. For the baseline, divide each carrier's total on-time arrivals by its total flights. For direct standardization, multiply each route rate by that route's fraction of **both carriers' combined arrivals**, then sum. Equal weights provide a sensitivity check.
3. Resample 90 whole days with replacement 5,000 times using seed 20270102. Each draw keeps both carriers and all routes together to preserve shared weather. Recalculate rates and weights in each draw, then take the 2.5th and 97.5th percentiles of the A minus B gap. Round only for display.

## Synthetic data and limits

All counts come from the seeded NumPy generator in [analysis.py](analysis.py). The [Bureau of Transportation Statistics](https://www.bts.gov/topics/airline-time-tables) supplies the definition of on time, meaning a gate arrival less than 15 minutes late. The simulation draws binary outcomes directly. No airline records were used.

For each of 90 independent days, arrivals follow Poisson draws plus one per cell to guarantee coverage. Poisson means in table order are (5, 9, 22) for A and (19, 9, 4) for B. Base probabilities are 0.90, 0.80 and 0.65. Both airlines share a daily weather shock and daily route shocks, independent zero-mean normal draws with standard deviations 0.04 and 0.02 respectively. A gets a four-point advantage by design. Probabilities are clipped to the unit interval before binomial sampling.

The example illustrates how a comparison changes with its denominator. It cannot establish a causal airline effect or predict real delays. The intervals reflect variation across simulated days under fixed assumptions. Cancellations, time of day, connecting flights and persistent disruptions are outside the model. Historical route rates may change if an airline reallocates capacity.

## Reproduce

From this folder with Python 3.12 in a fresh virtual environment, run

```sh
python -m pip install -r requirements.txt
python analysis.py
python -m unittest -v
```

The script regenerates [540 daily carrier-route records](results/daily.csv), [counts, weights, rates and intervals](results/summary.json) and the chart above without network access. In the JSON, matrices use carrier rows and route columns in the listed order. Weights are fractions and gaps are percentage points.

AI assistance was used to design the simulation, write and test the analysis, draft the documentation and caption, and generate the two editorial illustrations. Matplotlib draws the comparison directly from the computed results.

<!-- linkedin-date: 2027-01-01 -->
