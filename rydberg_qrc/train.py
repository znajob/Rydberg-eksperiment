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


def memory_capacity(X, inputs, washout, max_delay, lam=1e-8, train_frac=0.5):
    """Linear short-term memory capacity from a reservoir design matrix.

    Assumes row ``k`` of ``X`` was produced from ``inputs[washout + k]``. For each
    delay ``tau`` a linear readout is trained to recall ``inputs[t - tau]``, and
    ``MC_tau`` is the squared Pearson correlation between target and prediction
    on a held-out tail. Returns ``(mc_per_delay, total_mc)`` with
    ``total_mc = sum_tau MC_tau`` summed over ``tau = 0 .. max_delay``.

    NOTE: the sum *includes* the delay-0 term (recall of the current input),
    which Jaeger's memory capacity ``MC = sum_{tau>=1} MC_tau`` excludes.
    Numbers reported from this function are therefore up to ~1 larger than the
    strict Jaeger MC; subtract ``mc_per_delay[0]`` (or sum from index 1) when
    comparing with the literature.
    """
    inputs = np.asarray(inputs, dtype=float)
    n = len(X)
    idx = np.arange(n) + washout
    mcs = []
    for tau in range(max_delay + 1):
        valid = idx - tau >= 0
        Xv, yv = X[valid], inputs[idx[valid] - tau]
        nt = int(len(Xv) * train_frac)
        w = ridge_fit(Xv[:nt], yv[:nt], lam)
        pred, ytrue = predict(Xv[nt:], w), yv[nt:]
        if np.std(pred) == 0 or np.std(ytrue) == 0:
            mcs.append(0.0)
        else:
            r = np.corrcoef(pred, ytrue)[0, 1]
            mcs.append(float(r ** 2) if np.isfinite(r) else 0.0)
    mcs = np.array(mcs)
    return mcs, float(mcs.sum())


def nrmse(y_true, y_pred):
    """Normalised root-mean-square error (normalised by the target std)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    std = np.std(y_true)
    return rmse / std if std > 0 else rmse


def task_nmse(X, target, washout, lam=1e-8, train_frac=0.5):
    """Train a linear readout to reproduce ``target`` and return test NMSE.

    Row ``k`` of ``X`` corresponds to ``target[washout + k]``. NMSE is the mean
    squared error normalised by the target variance on a held-out tail.
    """
    target = np.asarray(target, dtype=float)
    y = target[washout: washout + len(X)]
    nt = int(len(X) * train_frac)
    w = ridge_fit(X[:nt], y[:nt], lam)
    pred, ytrue = predict(X[nt:], w), y[nt:]
    var = np.var(ytrue)
    return float(np.mean((pred - ytrue) ** 2) / var) if var > 0 else float("inf")
