# Motor Fault Validation

Across 50 simulated fleets, a nearest-neighbor fault classifier scored 98.7% balanced accuracy on familiar motors and 66.3% on unseen motors.
<!-- portfolio-tech: Python, NumPy, scikit-learn, Matplotlib -->

<!-- daily-project:2026-12-25 -->

A maintenance team wants to screen newly installed motors. If one motor contributes many vibration readings, a model can recognize that motor from its distinctive vibration pattern. Removing its ID column still leaves the pattern intact. Which model would you choose after holding out entire motors?

![Paired comparison of balanced accuracy with shared and unseen motors, with and without a simulated fault signal](validation.png)

## The model choice flips

| Signal in the readings | Model | Shared motors, audit only | Unseen motors | Mean gap in percentage points |
|---|---|---:|---:|---:|
| Present | 5 nearest neighbors | 98.7% | 66.3% | 32.3 |
| Present | Logistic regression | 77.5% | 74.1% | 3.4 |
| Removed | 5 nearest neighbors | 97.8% | 50.9% | 46.9 |
| Removed | Logistic regression | 60.8% | 51.3% | 9.5 |

For new equipment, logistic regression led by 7.8 percentage points in the signal scenario. In the negative control, each motor kept its random label but the generator removed the fault effect. Nearest neighbors still scored 97.8% on familiar machines. Their stable signatures alone let the model recover labels it had already seen.

The nearest-neighbor gap with a fault signal was positive in all 50 fleets. The middle 80% of paired gaps spanned 23.3 to 41.7 points (empirical 10th and 90th percentiles). These measure variation across simulations. All gaps use unrounded scores.

## How to audit a split

1. **Choose the deployment unit.** Each fleet contains three blocks of 60 motors, each with 30 faulty and 30 healthy. Reserve the last four readings from every motor in block C as fixed queries.
2. **Build the clean evaluation.** Train on ten readings per motor in blocks A and B. Check that the training and query motor IDs have an empty intersection.
3. **Run an intentional leakage check.** Replace B with the first ten readings from each motor in C. Both fits see 1,200 training readings and the same 240 queries. No exact window repeats. Only the clean evaluation estimates performance on new motors.
4. **Score once per motor.** Fit a fresh standardizer on training data for each model and split. Use five equally weighted Euclidean neighbors or L2 logistic regression with C = 1. Average the four predicted fault probabilities and classify at 0.5 or higher. Balanced accuracy averages sensitivity and specificity. Always predicting healthy scores 50%.
5. **Repeat with the fault effect removed.** Keep labels, motor signatures and measurement noise fixed within each pair. Model settings and thresholds are fixed across runs. No motor IDs enter either classifier.

## Data and scope

All inputs are synthetic. NumPy seeds 20261225 through 20261274 generate independent fleets. Each window contains eight dimensionless features representing log vibration energies. A motor has a fixed standard Gaussian signature in each channel, plus independent Gaussian noise with standard deviation 0.45 per reading. A fault adds 1.0, 0.8 and 0.5 to the first three channels respectively in the signal scenario.

The experiment assumes stable fault status and strong motor signatures. The shared split deliberately exposes every test motor during training. The size of the gap depends on those choices. Real equipment changes load, operating conditions and fault status. This simulation cannot establish field accuracy or predict failure times.

The question draws on [Vieira et al. (2026), Towards a more realistic evaluation of machine learning models for bearing fault diagnosis](https://doi.org/10.1016/j.ymssp.2026.114640). The simulation and measured results are original to this project. No external sensor data are used.

## Reproduce

From this folder with Python 3.12, run the following in a terminal. On Windows, activate the environment with `.venv\Scripts\activate` in Command Prompt.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python analysis.py
```

The script regenerates [fleet scores](fleets.csv), [summary statistics](results.json) and the [chart](validation.png) beside the source. Each CSV row is one seed and scenario. Scores use percent and gaps use percentage points.

AI assistance was used to design the simulation, implement the analysis and tests, and prepare the documentation, caption and cover illustration.

<!-- linkedin-date: 2026-12-25 -->
