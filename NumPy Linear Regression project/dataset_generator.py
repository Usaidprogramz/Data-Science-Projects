"""
dataset_generator.py
---------------------
Generates a synthetic dataset for Linear Regression using pure NumPy.

Functions
---------
generate_dataset(n_samples, n_features, noise, seed)
    Creates a synthetic feature matrix X and target vector y using
    np.random.randn() and np.random.uniform().
"""

import numpy as np


def generate_dataset(n_samples=200, n_features=3, noise=5.0, seed=42):
    """
    Generate a synthetic linear-regression dataset.

    Parameters
    ----------
    n_samples : int
        Number of data points (rows).
    n_features : int
        Number of independent features (columns).
    noise : float
        Standard deviation of Gaussian noise added to the target.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
        Feature matrix generated with np.random.uniform().
    y : np.ndarray, shape (n_samples, 1)
        Target vector generated from a "true" linear relationship
        plus Gaussian noise (np.random.randn()).
    true_weights : np.ndarray
        The underlying weights used to build y (useful for sanity checks).
    """
    rng_seed = np.random.seed(seed)

    # Features drawn from a uniform distribution (e.g. simulating
    # real-world ranges like age, income, temperature, etc.)
    X = np.random.uniform(low=-10.0, high=10.0, size=(n_samples, n_features))

    # "True" underlying weights and bias that define the linear relationship
    true_weights = np.random.uniform(low=-5.0, high=5.0, size=(n_features, 1))
    true_bias = np.random.uniform(-3.0, 3.0)

    # Gaussian noise using np.random.randn()
    noise_term = noise * np.random.randn(n_samples, 1)

    # Linear relationship: y = X . W + b + noise
    y = X @ true_weights + true_bias + noise_term

    return X, y, true_weights


if __name__ == "__main__":
    X, y, w = generate_dataset()
    print("Feature matrix shape:", X.shape)
    print("Target vector shape:", y.shape)
    print("True weights used to generate data:\n", w)
