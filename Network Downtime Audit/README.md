# Network Downtime Audit

Merging overlapping alerts with a running maximum in SQL prevented 37 of 120 simulated sites from being wrongly flagged below 99.9% uptime.
<!-- portfolio-tech: Python, SQLite, Matplotlib -->

<!-- daily-project:2026-12-28 -->

## How much of the month did we observe?

The [monitoring report](monitoring.csv) applies simulated collection gaps to the same 120 sites and 1,456 alerts. **Monitoring coverage was 98.01%.** During the time we could observe, availability was **99.901846%**. The remaining 103,200 site-minutes are unknown, so this result cannot establish whether the network met a full-month target.

| Metric | Calculation across 120 sites | Result |
|---|---|---:|
| Monitoring coverage | Observed minutes ÷ scheduled minutes | 5,080,800 / 5,184,000 |
| Observed availability | Up minutes ÷ observed minutes | 5,075,813 / 5,080,800 |
| Confirmed downtime | Outage minutes inside monitoring windows | 4,987 |
| Unknown time | Scheduled minutes outside monitoring windows | 103,200 |

Site 2 illustrates why both percentages matter. It was up for all 29 observed days, giving it 100% observed availability and 96.67% coverage. The missing day stays unknown. Site 120 had no monitoring at all, so coverage is 0% and availability is undefined (blank in CSV).

[Python](analysis.py) generates 39 fully observed sites, 40 with a one-hour gap, 40 with a one-day gap and one with no data. To use your own collector logs, pass outage and observation intervals as separate lists of `(site, start_min, end_min)` to `monitoring_report(alerts, windows, horizon, sites)`. Sites are numbered from 1. Start minutes are inclusive and end minutes exclusive. Supply windows when monitoring was working, including periods without any alerts.

[merge.sql](merge.sql) clips and merges each list independently per site. [coverage.sql](coverage.sql) counts only the intersections as downtime. Observed minutes without an outage count as up. Up, down and unknown sum to the reporting window. Fleet percentages use total minutes so a short observation carries proportionally less weight. In this simulation, 118 of the original 5,105 outage minutes fall in gaps. Real collector logs alone cannot reveal what happened during those gaps.

## Can extra monitoring make a network look less reliable?

The original benchmark assumes complete monitoring. A site has a 30-day uptime target of 99.9%. That allows 43.2 minutes of downtime, so the first failing whole minute is 44. A site-minute counts one minute of downtime at one site. Two sites down simultaneously cost two site-minutes. Two alerts at the same site in the same minute cost one.

![Site-minutes and incorrect uptime flags as redundant alerts increase](downtime.png)

Holding downtime fixed, the simulation adds up to three redundant alerts per base alert. The reference counts distinct minutes separately at each site. Exactly 53 sites miss the target in every scenario.

| Extra alerts per base alert | Alert rows | Sum of durations | Previous end | Running maximum | False flags, sum / previous / maximum |
|---:|---:|---:|---:|---:|---:|
| 0 | 364 | 5,112 | 5,105 | 5,105 | 0 / 0 / 0 |
| 1 | 728 | 6,607 | 5,105 | 5,105 | 18 / 0 / 0 |
| 2 | 1,092 | 8,094 | 5,375 | 5,105 | 33 / 4 / 0 |
| 3 | 1,456 | 9,668 | 5,641 | 5,105 | 37 / 7 / 0 |

The three duration columns are site-minutes. In the last scenario, summing durations sends 90 sites for review. Using just the previous end sends 60. The running maximum sends 53 and agrees with the reference at all 120 sites. Even with no extra monitors, one site's base alerts overlap. Checking only the number of failures would hide that error.

## SQL tip

Consider alerts covering minutes [0, 20), [2, 4) and [8, 12). The third starts after minute 4, but the first is still open. Summing returns 26 minutes. Grouping by the previous end via LAG returns 24. The correct total is 20.

```sql
max(hi) OVER (
    PARTITION BY site ORDER BY lo, hi DESC, id
    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
) AS prior_end
```

[The query](merge.sql) clips alerts to the reporting window. It excludes the current row from the maximum so that a new gap is detectable. A start beyond the prior maximum begins a new episode. A cumulative sum numbers episodes, then each contributes its last end minus its first start. Touching intervals merge. The previous-end comparison changes only the window function. No model is trained or tuned. This is a retrospective accounting check, so complete end times must be available.

## Reproduce

Use Python 3.12 with SQLite window functions. Tested with Python 3.12.16 and SQLite 3.55.0. From this folder run in a fresh environment:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
python -m unittest -v
```

[Results](results.json) include errors and flags by method. [Site totals](site_minutes.csv) include all 480 site-scenario pairs, even sites without alerts. Run the script again to regenerate the chart and all three data files.

## Data and scope

All data is synthetic. Python's random generator uses seed 281226. Each of 120 sites draws 0–6 base alerts uniformly. Starts are uniform integer minutes from -25 to 43,199 and durations are 4–25 minutes. Each extra layer samples a start inside each original interval and a finish from the next minute through its end, both uniformly. Base alerts stay fixed. This deliberately tests nested intervals, without estimating how often they occur in real networks.

Both experiments assume accurate clocks and full loss of service during each alert. The method cannot recover unobserved downtime or distinguish planned maintenance. The Python set of minutes is a small-scale independent check and would be expensive at finer resolutions.

AI assistance was used to design the simulation, implement and test the analysis, draft the text and generate the cover. Matplotlib draws the chart from the computed results.

<!-- linkedin-date: 2026-12-28 -->
