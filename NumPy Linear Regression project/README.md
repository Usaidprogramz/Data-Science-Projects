# Pure NumPy Linear Regression & Data Matrix Engine

**Internship Project — Data Science / Artificial Intelligence Track**

A complete implementation of Linear Regression built entirely from
scratch using only **NumPy** — no Scikit-learn, no ML frameworks.
The project focuses on the underlying matrix mathematics: feature
scaling, gradient descent optimization, and statistical model
evaluation.

---

## Learning Outcomes

- Understand matrix-based machine learning
- Perform feature normalization (Z-score)
- Implement gradient descent from scratch
- Build a Linear Regression model using NumPy
- Evaluate model performance using statistical metrics (MAE, RMSE, R²)

---

## Project Structure

```
numpy-linear-regression/
│── linear_regression.py     # Core model: math engine + training loop
│── dataset_generator.py     # Synthetic dataset generation
│── utils.py                 # Normalization, bias column, metrics
│── results/                 # Saved cost history + metrics after training
│── README.md
```

---

## 1. Data Matrix Pipeline

**Synthetic dataset** (`dataset_generator.py`)
Generated with `np.random.uniform()` for features and `np.random.randn()`
for Gaussian noise, built on top of a known linear relationship
`y = X·W_true + b_true + noise` so the model's recovered weights can be
sanity-checked against ground truth.

**Z-Score Normalization** (`utils.py`)

```
X_norm = (X - mean) / std
```

implemented with `np.mean()` and `np.std()`, fit on the training set
and re-applied to the test set to avoid data leakage.

**Bias column** — a column of ones is prepended to the feature matrix
using `np.hstack()` (and an alternate `np.c_[]` implementation is
included) so the model can learn an intercept term.

---

## 2. Matrix Math Engine

| Component | Formula | NumPy |
|---|---|---|
| Hypothesis | ŷ = XW | `X @ W` / `np.dot(X, W)` |
| Cost (MSE) | J(W) = (1/2m)·Σ(ŷ − y)² | vectorized `np.sum` |
| Gradient | ∇J(W) = (1/m)·Xᵀ(ŷ − y) | `X.T @ errors` |

All operations are fully vectorized — no Python-level loops over
individual samples or features.

---

## 3. Training & Optimization

`LinearRegressionNumPy.fit()` runs batch **Gradient Descent**:

```
W = W - α · ∇J(W)
```

- Configurable learning rate (`learning_rate`) and iteration count (`n_iterations`)
- Cost is recomputed and logged every iteration
- Cost history is stored in a NumPy array (`self.cost_history`) and
  exported to `results/cost_history.csv` after training

---

## 4. Model Evaluation

Implemented in `utils.py`, using only NumPy:

- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error
- **R² Score** — Coefficient of Determination

Both training-set and held-out test-set metrics are printed and saved
to `results/metrics.txt`.

---

## How to Run

```bash
cd numpy-linear-regression
python linear_regression.py
```

Example output:

```
Iteration     0 | Cost: 729.451793
Iteration   100 | Cost: 10.990143
...
--- Training Set Performance ---
MAE: 3.7342
RMSE: 4.6836
R2: 0.9849

--- Test Set Performance ---
MAE: 4.2564
RMSE: 5.2453
R2: 0.9861
```

Results (cost history + metrics) are written to the `results/` folder.

---

## Requirements

- Python 3.8+
- NumPy (`pip install numpy`)

No other dependencies — by design, this project uses **NumPy only**.

---

## Possible Extensions

- Add L2 regularization (Ridge Regression) to the cost/gradient
- Implement mini-batch or stochastic gradient descent
- Add a Matplotlib plot of `cost_history` vs. iteration
- Extend `dataset_generator.py` to load real CSV datasets
