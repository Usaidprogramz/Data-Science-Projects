# Bike Share Rebalancing

Allocating 16 bikes by average demand gaps served 267 more requests than an even split across eight stations over 90 simulated mornings.
<!-- portfolio-tech: Python, NumPy, Matplotlib -->

<!-- daily-project:2026-12-23 -->

## A morning dispatch decision

A depot has 16 bikes to distribute before the rush. Each of eight stations starts with a known inventory and a limited number of docks. Which fixed loading plan serves the most requests?

![Mean gap averaged 14.92 missed rides per morning, stockout risk 15.29 and even split 17.89. Risk improved service at Campus and Hill but reduced it at four other stations.](comparison.png)

## Read the two panels

**Network performance.** The left panel counts unmet requests, so lower is better. All plans faced the same 5,297 requests.

| Plan | Missed | Served | Share served |
| --- | ---: | ---: | ---: |
| Even split | 1,610 | 3,687 | 69.61% |
| Mean gap | 1,343 | 3,954 | 74.65% |
| Stockout risk | 1,376 | 3,921 | 74.02% |

**Station trade-offs.** The right panel compares risk with equal delivery. Campus gained 317 rides and Hill gained 88. Four stations lost a combined 171 rides, leaving a net gain of 234. A manager who needs minimum service in each neighborhood could add a delivery floor and measure the cost in total rides.

The simpler mean-gap plan beat risk by 33 rides. It sent two more bikes to Harbor at the expense of Hill and Library. Harbor gained 116 rides while Hill and Library lost 39 and 44. That is the full difference between the plans.

| Station | Opening bikes | Docks | Even | Mean gap | Risk |
| --- | ---: | ---: | ---: | ---: | ---: |
| Campus | 5 | 16 | 2 | 7 | 7 |
| Market | 7 | 14 | 2 | 2 | 2 |
| Museum | 6 | 12 | 2 | 0 | 0 |
| Harbor | 4 | 12 | 2 | 4 | 2 |
| Park | 6 | 12 | 2 | 0 | 0 |
| Hill | 3 | 10 | 2 | 3 | 4 |
| Library | 4 | 10 | 2 | 0 | 1 |
| West | 5 | 12 | 2 | 0 | 0 |

## How the plans work

Each morning starts from the same opening inventory. Only departures occur during the window. A missed request is one that exceeds available stock. Plans use the first 180 mornings, then stay fixed for the final 90. No test demand enters the allocation.

- **Even split** delivers two bikes per station.
- **Mean gap** repeatedly gives the next bike to the station with the largest historical mean demand minus current stock.
- **Stockout risk** chooses the station where demand exceeded current stock most often in training. A bike there would have served exactly one extra request on each such morning.

Each rule excludes full stations and breaks ties by table order. The risk rule minimizes training misses because the benefit of another bike at any station can only decrease as stock rises. Taking the largest available benefit at each step therefore selects the best feasible sequence of marginal gains. That guarantee ends at the training sample.

A paired bootstrap resamples 90 entire test mornings with replacement 10,000 times (seed 231227). The 95% percentile interval for extra rides per morning under risk was 2.08 to 3.12 versus even and −0.61 to −0.13 versus mean gap. These intervals condition on the fitted plans and assume independent mornings.

## Data and limits

All station names, capacities, opening inventories and requests are synthetic. No external dataset is needed. The simulation in analysis.py uses NumPy seed 231226. Each station's Poisson request rate is its baseline multiplied by a shared daily Gamma shock and an independent station shock. Both multipliers have mean one. The shared shape is 25 and the station shapes and rates are in simulate().

The [Citi Bike redistribution program](https://help.citibikenyc.com/hc/en-us/articles/50459504843149-Bike-Angels) illustrates the operational motivation. No Citi Bike records or parameters were used. Real rental logs may hide demand after bikes run out. Returns, travel costs, nearby alternatives and changing demand could all change the ranking. The trial estimates no real fleet impact.

## Reproduce

Run from this folder with Python 3.12 (tested with 3.12.16).

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python analysis.py
```

The analysis regenerates comparison.png and [results.json](results.json). Station arrays follow the table order. Positive fewer_missed values favor risk. Tests include an exhaustive small-network comparison and a check that changing test demand leaves every delivery plan unchanged.

AI assistance was used to design the simulation, write and test the code, interpret results, draft the documentation and caption, and generate the editorial cover. Matplotlib drew the chart directly from the analysis.

<!-- linkedin-date: 2026-12-23 -->
