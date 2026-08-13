"""
utils.py
--------
Utility functions for the NumPy Linear Regression engine:
    - Z-score feature normalization
    - Bias column augmentation
    - Evaluation metrics (MAE, RMSE, R^2)

All operations use only NumPy.
"""

import numpy as np


def z_score_normalize(X):
    """
    Apply Z-score normalization to each feature (column) of X.

        X_norm = (X - mean) / std

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)

    Returns
    -------
    X_norm : np.ndarray
        Normalized feature matrix.
    mean : np.ndarray
        Per-feature mean (needed to normalize new/unseen data later).
    std : np.ndarray
        Per-feature standard deviation.
    """
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)

    # Avoid division by zero for constant columns
    std_safe = np.where(std == 0, 1, std)

    X_norm = (X - mean) / std_safe
    return X_norm, mean, std


def add_bias_column(X):
    """
    Prepend a column of ones to X so the model can learn an intercept term.

    Uses np.hstack() / np.c_[] under the hood.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)

    Returns
    -------
    X_bias : np.ndarray, shape (n_samples, n_features + 1)
    """
    ones = np.ones((X.shape[0], 1))
    # np.hstack combines the bias column and the feature matrix
    X_bias = np.hstack((ones, X))
    return X_bias


def add_bias_column_alt(X):
    """
    Alternative implementation using np.c_[] (kept to demonstrate both
    approaches required by the project spec).
    """
    return np.c_[np.ones(X.shape[0]), X]


# --------------------------------------------------------------------------
# Evaluation Metrics
# --------------------------------------------------------------------------

def mean_absolute_error(y_true, y_pred):
    """MAE = (1/m) * sum(|y_pred - y_true|)"""
    return np.mean(np.abs(y_pred - y_true))


def root_mean_squared_error(y_true, y_pred):
    """RMSE = sqrt( (1/m) * sum((y_pred - y_true)^2) )"""
    return np.sqrt(np.mean((y_pred - y_true) ** 2))


def r2_score(y_true, y_pred):
    """
    R^2 = 1 - (SS_res / SS_tot)

    SS_res = sum((y_true - y_pred)^2)   -> residual sum of squares
    SS_tot = sum((y_true - mean(y_true))^2) -> total sum of squares
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)


def evaluate_model(y_true, y_pred):
    """
    Convenience wrapper that returns all three metrics as a dict.
    """
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }
