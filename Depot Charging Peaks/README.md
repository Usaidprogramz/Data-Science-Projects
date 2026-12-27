# Depot Charging Peaks

On 245 simulated EV depot days, hourly averages missed 64 of 67 daily peaks that reached 450 kW in 15-minute readings. A calibrated half-hour alert missed three.
<!-- portfolio-tech: Python, NumPy, Matplotlib -->

## Can an hourly export flag busy charging days?

On day 140, the depot drew an average of 450 kW for one quarter hour. Its busiest full hour averaged 416.25 kW. Both exports recorded the same total energy, yet only one triggered the 450 kW alert.

![Day 140 power profiles and counts of missed days and false alarms on the test set](peaks.png)

For a retrospective review, keep the quarter-hour data if available. If storage limits force a longer interval, the calibrated half-hour rule flagged 74 days for review and found 64 of the 67 target days. Capturing all 67 with the calibrated hourly rule took 150 reviews. Whether three missed days justify 76 extra reviews depends on the cost of a miss.

## Results on days 121–365

A target day has at least one fixed 15-minute block averaging **450 kW or more**. A false alarm flags a day below that threshold. The table counts days, even if several blocks crossed the limit.

| Export | Alert threshold (kW) | Hits | Misses | False alarms | Correct negatives |
|---|---:|---:|---:|---:|---:|
| Hourly, direct | 450 | 3 | 64 | 0 | 178 |
| Hourly, calibrated | 289.17 | 67 | 0 | 83 | 95 |
| Half-hour, direct | 450 | 38 | 29 | 0 | 178 |
| Half-hour, calibrated | 407.5 | 64 | 3 | 10 | 168 |

Calculations retain full precision. The hourly peak fell short of the quarter-hour peak by 69.18 kW on average across all 245 days. The half-hour gap averaged 21.83 kW. Because the blocks align, each hourly mean averages four quarter-hour means and can never exceed their maximum. This explains the zero false alarms at the original cutoff.

## Data and evaluation

All data are synthetic. NumPy seed 20261227 generates 365 independent days with 24 vans, each drawing 25 kW at a dedicated charger. For each day:

1. Draw a return-wave center uniformly from 17:00 through 17:59 and a standard deviation uniformly between 15 and 55 minutes.
2. Sample normal arrival times around that center, round to minutes and clip to 14:00–20:30. Each van plugs in immediately for a uniformly sampled 30–90 whole minutes.
3. Sum active sessions from 14:00 to 22:00. Compute aligned, non-overlapping averages at each resolution and verify that integrated energy matches the sum of session kWh.
4. For each coarse resolution, take the smallest daily peak among target days in the first 120 days. This is the highest inclusive threshold that misses none of those calibration cases. Freeze it before scoring the last 245 days against the direct rule. The plot illustrates the first hourly miss in the test period.

The [IEA Global EV Outlook 2026](https://www.iea.org/reports/global-ev-outlook-2026/electric-vehicle-charging-chap-6-and-10) discusses depot charging. The [US Department of Energy guide](https://www.energy.gov/sites/prod/files/2020/11/f80/federal-workplace-charging-program-guide.pdf) explains why 15-minute demand matters. These provide context only. The scenario, equipment ratings and review threshold are illustrative assumptions.

## Reproduce

Use Python 3.12 (tested with 3.12.16) from this folder in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python analysis.py
python -m unittest -v
```

The script regenerates [results.json](results.json) and the chart without network access. The JSON includes the full cutoffs, mean and 90th percentile peak gaps, and confusion counts.

## Limits and authorship

This retrospective screen cannot predict an overload in advance or estimate a utility bill. Real facilities have other loads, variable charging rates, seasonal patterns and tariff-specific metering windows. Test any threshold on local meter history before using it. Zero observed misses in one synthetic sample gives no guarantee on future days.

AI assistance was used for the study design, Python analysis, tests, documentation, caption and cover illustration. The chart comes from the simulation.

<!-- daily-project:2026-12-27 -->
<!-- linkedin-date: 2026-12-27 -->
