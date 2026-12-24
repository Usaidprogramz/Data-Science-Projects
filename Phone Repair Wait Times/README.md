# Phone Repair Wait Times

In simulated phone repairs with a stable parts mix, Kaplan-Meier cut mean absolute error in seven-day completion from 9.655 points with closed tickets alone to 0.525 points.
<!-- portfolio-tech: Python, NumPy, Matplotlib -->

<!-- daily-project:2026-12-24 -->

A customer drops off a phone on Friday. By Sunday, the shop knows the repair has taken at least two days. It still does not know whether the phone will be ready within a week. Dropping that ticket from a report gives fast repairs more influence.

## What the shop can measure

The target is the fraction of **all phones received during 21 days** that will be ready within seven days of arrival. The report runs at the end of day 21. Estimates use only information available then. The simulator keeps eventual outcomes separate for scoring.

![Mean error and central 90 percent of simulated errors for three ways of reporting repair completion](errors.png)

| Scenario | Estimator | Mean estimate | Actual mean | Mean absolute error (points) |
|---|---|---:|---:|---:|
| Stable | Closed only | 78.41% | 68.76% | 9.655 |
| Stable | Mature cohort | 68.75% | 68.76% | 0.845 |
| Stable | Kaplan-Meier | 68.77% | 68.76% | 0.525 |
| More parts delays | Closed only | 74.38% | 52.00% | 22.374 |
| More parts delays | Mature cohort | 65.42% | 52.00% | 13.417 |
| More parts delays | Kaplan-Meier | 57.37% | 52.00% | 5.362 |

Mean absolute error averages the size of each shop's miss. The chart shows signed errors, where positive means too optimistic. The intervals describe variation across simulated shops. They are not confidence intervals.

## How to reproduce it

Use Python 3.12 in this folder.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python repairs.py
```

On Windows, activate with `.venv\Scripts\activate`. The script regenerates [results.json](results.json) and [errors.png](errors.png) without downloads.

## Data and comparison

All data are synthetic. NumPy seed 24122026 generates 1,000 independent shops per scenario, each with 40 new tickets at the start of each day (840 total). The same random draws pair shops across scenarios. Base repair time follows a geometric distribution with a 30% daily probability of finishing, starting on day one. A parts delay adds seven days. Its probability is 25% throughout the stable scenario and rises to 80% for arrivals in the last week of the stress test. These are illustrative assumptions, not industry estimates.

1. **Closed only** divides jobs completed within seven days by all jobs closed by the cutoff. Slow repairs are less likely to appear in that denominator.
2. **Mature cohort** uses every ticket with at least seven days of possible follow-up. It measures older arrivals accurately but omits the newest six batches.
3. **Kaplan-Meier** uses open tickets for the time observed. On each day of repair age, divide completions by the number still observed and unfinished at the start of that day. Multiply the daily fractions remaining unfinished, then subtract the product from one. Count completions before removing tickets whose observation ends that day.

As a check, the stable population probability is 0.75 × (1 − 0.70⁷), about 68.82%. Tests also cover tied observations, empty risk sets, reproducibility and changing unseen outcomes without changing predictions.

## Where the estimate breaks

When recent phones need more parts, shorter follow-up and longer waits occur together. The pooled Kaplan-Meier estimate then overstates completion by 5.36 points on average. A shop could report mature cohorts separately and track parts delays by arrival week before quoting customers a turnaround rate. This model omits capacity limits, cancellations and repeat visits.

The [European Commission's July 2026 repair announcement](https://commission.europa.eu/news-and-media/news/right-repair-new-consumer-rights-easy-and-attractive-repairs-2026-07-31_en) motivated the timing question. Seven days is a hypothetical service target, not a legal threshold.

AI assistance was used to design the simulation, write and test the Python code, and prepare the chart, documentation, caption and cover illustration.

<!-- linkedin-date: 2026-12-24 -->
