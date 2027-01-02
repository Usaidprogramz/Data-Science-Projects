# Data Center Cooling Costs

In a simulated data center, switching cooling modes by hourly cost saved $12,439 over dry cooling in one year but required 5,308 m³ of water.
<!-- portfolio-tech: Python, NumPy, Matplotlib -->

<!-- daily-project: 2027-01-02 -->

## What is the option to switch worth?

A facilities team already has wet and dry cooling available. Should it run one mode all year or switch as weather, workload and electricity rates change? Compare three policies serving the same IT load over 8,760 hours. All figures are synthetic and in US dollars.

![Annual cost curves for three policies and their site water use at four dollars per cubic metre](costs.png)

At $4 per cubic metre of water and $2 per transition, dry cooling wins among the two fixed choices. The hybrid rule cuts that bill by **8.51%**. The $12,439 saving is also the most the operator could spend annually on additional hybrid controls and upkeep before losing this advantage.

| Policy | Cooling MWh | Makeup water (m³) | Mode changes | Annual operating cost |
|---|---:|---:|---:|---:|
| Always wet | 930.3 | 11,580 | 0 | $147,123 |
| Always dry | 1,318.0 | 0 | 0 | $146,144 |
| Switch by current cost | 1,057.4 | 5,308 | 398 | $133,705 |

The hybrid uses 54.2% less makeup water than wet cooling, yet still needs 5,308 m³ more than dry cooling. If the site cannot draw that much, the cheaper plan may be infeasible. The model imposes no water cap.

## Why hourly prices matter

For fixed modes, the break-even water price equals the sum of hourly extra dry-mode kWh times each hour's electricity price, divided by total wet-mode water in m³. Here it is **$3.92/m³**. Pricing every kWh at the unweighted average tariff gives **$3.47/m³** because extra dry cooling demand tends to coincide with expensive afternoons. At $3.70/m³ those two calculations recommend opposite fixed modes.

The hybrid starts in the cheaper mode, choosing wet on a tie. Each subsequent hour it switches only when the current hour's utility saving strictly exceeds the fee. It pays that fee once per change. The rule assumes current load, temperature and tariff are known, with no access to later observations. It can miss savings that build over several hours. The small dip in the hybrid curve occurs when a price change triggers a different switching sequence.

The annual crossover and cheaper fixed policy are retrospective benchmarks. Neither enters the switching rule. There is no fitted model or parameter search. Each point in the chart reruns the same rule at the displayed water price.

## Sensitivity and scope

- Across 200 paired synthetic years including the example, median savings against each year's cheaper fixed mode were $12,678. The 5th and 95th percentiles were $11,919 and $13,283. These describe variation under the generator's assumptions only.
- Raising the fee from $2 to $4 reduces transitions from 398 to 44 and annual savings from $12,439 to $7,401 in the example. Both the control decision and the bill change.
- Equal cooling service is assumed. Real decisions require equipment performance curves, humidity, minimum run times, water availability, local tariffs, maintenance and capital costs. Excludes demand charges, electricity for the common IT load and water used to generate power. Makeup water measures site intake, not total environmental impact.

## Data and context

All input data come from the seeded NumPy generator in [cooling.py](cooling.py). No customer records or external datasets are used. Seeds 20270102 through 20270301 are consecutive integers. Each draw uses a 365-day year, a seasonal and daily temperature cycle, persistent daily weather deviations and hourly noise. IT load oscillates around 1 MW with noise and a 0.7–1.3 MW range. Electricity is $0.19/kWh from 14:00 to 20:00 exclusive and $0.075/kWh otherwise.

For each IT kWh, let h be degrees Celsius above 15, floored at zero. Wet cooling uses 0.09 + 0.002h kWh and 1.2 + 0.015h litres of makeup water. Dry cooling uses an additional 0.012 + 0.004h kWh and no makeup water. These illustrative coefficients and prices are scenario choices.

[Berkeley Lab's 2026 briefing, slide 21](https://eta-publications.lbl.gov/sites/default/files/2026-11/data_center_energy_use_and_grid_impacts_eif_seminar_3_hoffman_lbnl_110426_final.pdf#page=21) describes the energy and water trade-off. [Microsoft's June 2026 account](https://blogs.microsoft.com/blog/2026/06/24/inside-microsofts-two-decade-push-to-cut-water-intensity-while-scaling-for-growth/) discusses using water during hot conditions. These sources motivate the question. The simulation does not estimate either organization's operations.

## Reproduce

Run inside this folder with Python 3.12. On Windows, activate with `.venv\\Scripts\\activate` instead of the second command.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python cooling.py
```

[results.json](results.json) contains the example bills, break-even rates, fee scenarios, simulation percentiles and all 101 price points. [annual.csv](annual.csv) gives one paired comparison per seed. [costs.png](costs.png) is drawn from the example year. Tests include independent billing examples, crossover checks and a prefix test for look-ahead.

AI assistance was used to design the scenario, write and test the code, prepare documentation and generate the two editorial illustrations. Matplotlib produces the analytical chart directly from the results.

<!-- linkedin-date: 2027-01-02 -->
