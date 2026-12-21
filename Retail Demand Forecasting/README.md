# Retail Demand Forecasting

In an 84-day simulation, using last week’s orders beat a four-week average after demand jumped. Before the jump, averaging reduced daily error from 12.55 to 10.46 orders.

<!-- daily-project:2026-12-21 -->

![Mean absolute errors by demand regime](results/errors.svg)

## A staffing decision

How many orders should a retailer prepare for tomorrow? Compare two simple forecasts using only past observations. For a Monday, the first uses last Monday's orders and the second averages the last four Mondays. The same rule applies to every weekday.

| Evaluation window | Days | Last week MAE | Four-week MAE |
| --- | ---: | ---: | ---: |
| Entire holdout | 84 | 15.298 | 15.955 |
| Before the jump | 42 | 12.548 | 10.464 |
| First two weeks after the jump | 14 | 34.571 | 38.768 |
| Remaining four weeks | 28 | 9.786 | 12.786 |

MAE is mean absolute error in orders per day. The four-week window dampens noise but keeps older, lower demand in the forecast for longer. Neither method anticipates the jump. The overall difference is less than one order per day, so I would test both on historical store data before changing staffing.

## Data and validation

The generator creates 168 daily observations starting January 6, 2025. It uses weekday-specific demand, growth of 0.08 orders per day, Gaussian noise with standard deviation 12 and a permanent increase of 38 orders on day index 126. Seed 42 fixes the simulation. These are synthetic observations.

The first 84 days provide history. For each subsequent day, both forecasts are computed before revealing that day's count. The known change date is used only for reporting. The comparison covers one simulated path, excludes holidays and treats overestimates and underestimates equally. Next, test multiple seeds and model the cost of understaffing separately.

## Reproduce

Use Python 3.12 with the standard library. Run from this directory.

```bash
python forecast.py
python -m unittest -v
```

[Daily predictions](results/forecasts.csv) · [Metrics](results/metrics.json) · [Tests](test_forecast.py)

Created with AI assistance for implementation, testing and documentation.
