# Cold Storage Sensor Drift

In a cold storage simulation, a cumulative sum (CUSUM) alarm detected sensor drift in a median of 125 minutes, compared with 240 minutes for a single-reading alarm.
<!-- portfolio-tech: Python, NumPy, Matplotlib -->

<!-- extra-project: 2026-12-30 -->

## How long can a small bias go unnoticed?

A temperature probe can drift slowly while each individual reading still looks plausible. I compared two ways of flagging disagreement with a second, co-located reference thermometer. The single-reading rule checks the current difference. CUSUM accumulates persistent positive differences and resets when the running score falls below zero.

![Median and 90th percentile detection delays in minutes](delay.png)

| Rule | Median delay | 90th percentile | False alarms on 2,000 healthy days | Early alarms on 2,000 drift days | Detected after onset |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single reading | 240 min | 295 min | 29 (1.45%) | 9 | 1,991 |
| CUSUM | 125 min | 150 min | 18 (0.90%) | 11 | 1,989 |

The median difference was 115 minutes. CUSUM also had two more pre-drift alarms on drift days. Each day ends at the first alarm for scoring. An alarm before drift begins is a premature alert and contributes no delay. Neither rule missed an entire drift day without alarming. The two medians therefore describe slightly different subsets of days.

## Experiment

- All observations are synthetic. NumPy seed 301226 produces three independent groups of 2,000 days each. Both rules see identical readings within each group.
- A daily trace contains 288 five-minute readings. The room cycles around 3 °C. Independent Gaussian noise has standard deviations of 0.18 °C for the probe and 0.08 °C for the reference. The shared temperature cancels in the difference.
- In the drift group only, the first biased sample at noon adds 0.01 °C. The bias grows by another 0.01 °C every five minutes.
- With difference d equal to probe minus reference, the one-sided score starts at zero each day and updates as S = max(0, S + d − 0.10). The allowance is fixed before evaluation.
- Each threshold uses the empirical 99th percentile of daily maximum scores from the first healthy group, rounded up to an observed score. The first strict crossing triggers an alarm. The other healthy group estimates false alarms independently. The 1% calibration target does not guarantee identical test rates.

Real sensors can share reference faults, display correlated noise or drift downward. This experiment covers one positive drift rate and assumes a reliable reference. It measures sensor disagreement and cannot establish safe storage temperatures.

## Reproduce

Use Python 3.12 from this folder.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python analysis.py
```

The script regenerates [metrics and thresholds](results.json) and the chart. No external data or network access is needed after installing dependencies. AI assisted with experiment design, implementation, testing, writing and the portfolio illustration.
