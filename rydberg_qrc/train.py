"""Linear readout training for reservoir computing.

Only the output weights are trained (ridge regression); the reservoir dynamics
are never optimised.
"""

import numpy as np


def ridge_fit(X, y, lam=1e-6):
    """Ridge regression weights: ``w = (X^T X + lam I)^{-1} X^T y``.

    ``X`` is the ``(n_samples, n_features)`` design matrix (include a bias
    column if an intercept is wanted). ``y`` may be 1D or 2D.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    A = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ y)


def predict(X, w):
    return np.asarray(X, dtype=float) @ w


def nrmse(y_true, y_pred):
    """Normalised root-mean-square error (normalised by the target std)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    std = np.std(y_true)
    return rmse / std if std > 0 else rmse
