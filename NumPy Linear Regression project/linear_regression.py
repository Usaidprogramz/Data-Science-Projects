"""
linear_regression.py
---------------------
A complete Linear Regression implementation built from scratch using
only NumPy (no Scikit-learn).

Implements:
    - Hypothesis function:  y_hat = X @ W
    - Cost function (MSE):  J(W) = (1/2m) * sum((y_hat - y)^2)
    - Gradient computation: dJ/dW = (1/m) * X.T @ (y_hat - y)
    - Gradient Descent optimization loop
    - Cost history tracking
"""

import numpy as np
import os

from dataset_generator import generate_dataset
from utils import (
    z_score_normalize,
    add_bias_column,
    evaluate_model,
)


class LinearRegressionNumPy:
    """
    Linear Regression trained via batch Gradient Descent, implemented
    purely with NumPy matrix operations.
    """

    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None          # shape (n_features_with_bias, 1)
        self.cost_history = None     # NumPy array of cost per iteration

    # ----------------------------------------------------------------
    # Math Engine
    # ----------------------------------------------------------------
    def _hypothesis(self, X, W):
        """y_hat = X @ W  (equivalently np.dot(X, W))"""
        return X @ W  # could also be written as np.dot(X, W)

    def _compute_cost(self, X, y, W):
        """
        Mean Squared Error cost function:
            J(W) = (1 / 2m) * sum((y_hat - y)^2)
        """
        m = X.shape[0]
        y_hat = self._hypothesis(X, W)
        errors = y_hat - y
        cost = (1 / (2 * m)) * np.sum(errors ** 2)
        return cost

    def _compute_gradient(self, X, y, W):
        """
        Gradient of the cost function w.r.t. weights:
            grad = (1/m) * X.T @ (y_hat - y)
        """
        m = X.shape[0]
        y_hat = self._hypothesis(X, W)
        errors = y_hat - y
        grad = (1 / m) * (X.T @ errors)
        return grad

    # ----------------------------------------------------------------
    # Training
    # ----------------------------------------------------------------
    def fit(self, X, y, verbose=False):
        """
        Train the model using batch Gradient Descent.
        An iterative optimization algorithm used to find the minimum of a function.
        In machine learning and neural networks, it works by taking repeated steps in the
        opposite direction of the function's gradient (the slope) to adjust parameters
        and reduce prediction error until it reaches the lowest possible loss.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features_with_bias)
            Feature matrix (already normalized + bias column added).
        y : np.ndarray, shape (n_samples, 1)
            Target vector.
        verbose : bool
            If True, prints cost every 100 iterations.
        """
        n_features = X.shape[1]
        self.weights = np.zeros((n_features, 1))
        self.cost_history = np.zeros(self.n_iterations)

        for i in range(self.n_iterations):
            cost = self._compute_cost(X, y, self.weights)
            grad = self._compute_gradient(X, y, self.weights)

            # Weight update rule: W = W - alpha * grad
            self.weights = self.weights - self.learning_rate * grad

            self.cost_history[i] = cost

            if verbose and (i % 100 == 0 or i == self.n_iterations - 1):
                print(f"Iteration {i:5d} | Cost: {cost:.6f}")

        return self

    def predict(self, X):
        """Predict targets for feature matrix X using learned weights."""
        return self._hypothesis(X, self.weights)


# ----------------------------------------------------------------------
# Script entry point: run the full pipeline end-to-end
# ----------------------------------------------------------------------
def train_test_split(X, y, test_ratio=0.2, seed=42):
    """Simple NumPy-only train/test split."""
    np.random.seed(seed)
    m = X.shape[0]
    indices = np.random.permutation(m)
    test_size = int(m * test_ratio)

    test_idx = indices[:test_size]
    train_idx = indices[test_size:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def main():
    # 1. Generate synthetic dataset
    X_raw, y, true_weights = generate_dataset(
        n_samples=300, n_features=3, noise=5.0, seed=42
    )

    # 2. Train/test split (on raw features, before normalization,
    #    to avoid data leakage from test set into training stats)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_ratio=0.2, seed=42
    )

    # 3. Z-score normalization (fit on train, apply same stats to test)
    X_train_norm, mean, std = z_score_normalize(X_train_raw)
    std_safe = np.where(std == 0, 1, std)
    X_test_norm = (X_test_raw - mean) / std_safe

    # 4. Add bias column
    X_train = add_bias_column(X_train_norm)
    X_test = add_bias_column(X_test_norm)

    # 5. Train the model
    model = LinearRegressionNumPy(learning_rate=0.05, n_iterations=1000)
    model.fit(X_train, y_train, verbose=True)

    # 6. Predict & Evaluate
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_metrics = evaluate_model(y_train, y_pred_train)
    test_metrics = evaluate_model(y_test, y_pred_test)

    print("\n--- Training Set Performance ---")
    for k, v in train_metrics.items():
        print(f"{k}: {v:.4f}")

    print("\n--- Test Set Performance ---")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")

    print("\nLearned Weights (bias + features):")
    print(model.weights.ravel())

    # 7. Save results (cost history + metrics) to results/ folder
    os.makedirs("results", exist_ok=True)
    np.savetxt("results/cost_history.csv", model.cost_history, delimiter=",",
               header="cost", comments="")

    with open("results/metrics.txt", "w") as f:
        f.write("Training Set Metrics\n")
        for k, v in train_metrics.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write("\nTest Set Metrics\n")
        for k, v in test_metrics.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write("\nLearned Weights (bias + features)\n")
        f.write(str(model.weights.ravel()))

    print("\nResults saved to results/cost_history.csv and results/metrics.txt")


if __name__ == "__main__":
    main()
