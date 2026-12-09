from __future__ import annotations

import numpy as np


def fwl_orthogonalize(
    target: np.ndarray,
    exposures: np.ndarray,
    weights: np.ndarray | None = None,
    ridge: float = 1e-8,
    add_intercept: bool = True,
) -> np.ndarray:
    """Project `target` onto the W-orthogonal complement of `exposures` via two-stage FWL projection."""
    if ridge < 0:
        raise ValueError("ridge must be non-negative.")
    y = np.asarray(target, dtype=np.float64)
    X = np.asarray(exposures, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("target must be a 1D array of length N.")
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or y.shape[0] != X.shape[0] or y.shape[0] == 0:
        raise ValueError("target and exposures must be non-empty with identical row count N.")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(X))):
        raise ValueError("target and exposures must contain only finite values.")

    N = y.shape[0]
    if weights is None:
        w = np.ones(N, dtype=np.float64) / float(N)
    else:
        w_raw = np.asarray(weights, dtype=np.float64)
        if w_raw.shape != (N,) or not np.all(np.isfinite(w_raw)) or np.any(w_raw < 0):
            raise ValueError("weights must be a finite, non-negative 1D array of length N.")
        w_sum = float(np.sum(w_raw))
        if w_sum <= 0.0:
            raise ValueError("weights must have a strictly positive sum.")
        w = w_raw / w_sum

    if add_intercept:
        # Stage 1 FWL: strip W-weighted intercept before solving to avoid ridge bias and catastrophic cancellation
        y_work = y - float(np.dot(w, y))
        X_work = X - (w @ X)[None, :]
    else:
        y_work = y
        X_work = X

    if X_work.shape[1] == 0:
        return y_work

    XtW = X_work.T * (w * float(N))[None, :]
    gram = XtW @ X_work + ridge * np.eye(X_work.shape[1], dtype=np.float64)
    beta = np.linalg.solve(gram, XtW @ y_work)
    resid = y_work - X_work @ beta
    if add_intercept:
        resid = resid - float(np.dot(w, resid))
    return resid
