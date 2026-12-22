# Checkout Experiment Audit

In 100,000 synthetic checkout A/B tests with equal conversion rates, stopping at the first significant daily lift produced 19.06% false wins versus 5.05% when testing only on day 14.

<!-- daily-project:2026-12-22 -->

## When should a team roll out a new checkout?

Suppose a team wants to ship checkout B as soon as it beats A. Each daily review offers another chance for random variation to look convincing. How much does that change the rollout decision, and what does a stricter rule cost?

![Cumulative rollout rates for three stopping rules under equal conversion and a one percentage point gain](results/decisions.png)

Each panel uses a different vertical scale. The diamond appears only on day 14 because the baseline makes no earlier decision.

| Decision rule | False wins at 5% vs 5% | Detection at 5% vs 6% | Mean days at 5% vs 6% |
| --- | ---: | ---: | ---: |
| Final day (baseline) | 5,054 | 82,945 | 14.00 |
| Daily | 19,060 | 90,259 | 5.75 |
| Adjusted daily | 1,976 | 56,313 | 10.51 |

Each count is out of 100,000 experiments. The unadjusted daily rule produced **14,006 extra false rollouts** relative to the baseline. With a real one percentage point lift, the adjusted daily rule saved 3.49 days on average but detected 26,632 fewer improvements than the baseline.

If the team can wait two weeks, a single planned decision kept false wins close to the 5% target while detecting about 83% of real lifts here. Teams that need early decisions should choose and evaluate a sequential design before launch.

## Simulation design

- **Data provenance.** [audit.py](audit.py) generates all observations from scratch with NumPy's default random generator and seed 20261222. No customer records or external downloads are involved. Each day brings 500 independent new visitors per arm for 14 days. Daily conversion counts are binomial. A converts at 5% throughout. B converts at 5% in one scenario and 6% in the other.
- **Comparison.** All three rules see the same visitor outcomes within each experiment. Each review uses cumulative conversions through that day only. We test whether B beats A using a one-sided pooled two-proportion z statistic. If pooled variance is zero, the score is zero.
- **Stopping.** The baseline tests once at 5% on day 14. Daily testing stops at the first crossing of the same threshold. Adjusted daily testing divides 5% by 14 using a Bonferroni correction. A trial without a win runs the full 14 days and keeps A. There is no early stop for poor performance.
- **Uncertainty.** The 95% Wilson intervals for false wins are 4.92–5.19% for the baseline, 18.82–19.30% for daily testing and 1.89–2.06% for adjusted daily testing. They measure Monte Carlo uncertainty for each rule separately.

## Reproduce

Run from this folder with Python 3.12 in a fresh virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python audit.py
```

The script regenerates the chart, [summary metrics and settings](results/metrics.json) and [daily decision counts](results/daily.csv). In the CSV, `first_wins` counts new decisions on each day and `rate` is the cumulative share of all experiments that declared B a winner.

## Limits and disclosure

The simulation assumes stable traffic, independent visitors and immediate conversions. Real checkouts can have repeat visits, delayed orders and changing traffic sources. The normal approximation is imperfect for discrete counts. Cumulative reviews share data, so the Bonferroni rule can be conservative. These results cover two scenarios and do not establish an optimal stopping rule or a real business impact.

AI assistance was used to design the simulation, write and test the Python code, produce the chart and documentation, and create the LinkedIn caption and cover. All reported counts come from the seeded simulation.
