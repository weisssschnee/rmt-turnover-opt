from __future__ import annotations

import numpy as np


def denoise_covariance_mp(returns: np.ndarray, min_eig_floor: float = 1e-6) -> np.ndarray:
    """Denoise sample covariance via Marchenko-Pastur bulk eigenvalue pooling with noise-variance adjustment."""
    if min_eig_floor < 0:
        raise ValueError("min_eig_floor must be non-negative.")
    R = np.asarray(returns, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] < 4 or R.shape[1] < 1:
        raise ValueError("returns must be a 2D (T, N) matrix with T >= 4 and N >= 1.")
    if not np.all(np.isfinite(R)):
        raise ValueError("returns must contain only finite values.")

    T, N = R.shape
    cov = np.atleast_2d(np.cov(R, rowvar=False, ddof=1))
    cov = 0.5 * (cov + cov.T)
    diag_var = np.maximum(np.diag(cov), 0.0)
    active = diag_var > 1e-15

    out = np.zeros((N, N), dtype=np.float64)
    n_act = int(np.sum(active))
    if n_act == 0:
        return out
    if n_act == 1:
        idx = int(np.flatnonzero(active)[0])
        out[idx, idx] = max(float(diag_var[idx]), min_eig_floor)
        return out

    cov_act = cov[np.ix_(active, active)]
    vols_act = np.sqrt(diag_var[active])
    corr = cov_act / np.outer(vols_act, vols_act)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)

    eigvals, eigvecs = np.linalg.eigh(corr)
    q = float(n_act) / float(max(1, T - 1))

    # Iteratively adjust residual noise variance sigma^2 = 1 - sum(signal_eigs) / n_act (Laloux et al. 1999)
    sigma2 = 1.0
    for _ in range(8):
        lambda_plus = sigma2 * ((1.0 + np.sqrt(q)) ** 2)
        sig_mask = eigvals > lambda_plus
        if not np.any(sig_mask) or np.all(sig_mask):
            break
        new_sigma2 = max(1.0 - float(np.sum(eigvals[sig_mask])) / float(n_act), min_eig_floor)
        if abs(new_sigma2 - sigma2) <= 1e-8:
            sigma2 = new_sigma2
            break
        sigma2 = new_sigma2

    lambda_plus = sigma2 * ((1.0 + np.sqrt(q)) ** 2)
    bulk_mask = eigvals <= lambda_plus
    cleaned = eigvals.copy()
    if np.any(bulk_mask):
        cleaned[bulk_mask] = max(float(np.mean(eigvals[bulk_mask])), min_eig_floor)
    cleaned = np.maximum(cleaned, min_eig_floor)
    cleaned = cleaned * (float(n_act) / float(np.sum(cleaned)))

    corr_clean = eigvecs @ np.diag(cleaned) @ eigvecs.T
    d_inv = 1.0 / np.sqrt(np.maximum(np.diag(corr_clean), 1e-12))
    corr_clean = corr_clean * np.outer(d_inv, d_inv)
    out[np.ix_(active, active)] = corr_clean * np.outer(vols_act, vols_act)
    return 0.5 * (out + out.T)


def absorption_ratio(cov_or_corr: np.ndarray, n_components: int = 1) -> float:
    """Kritzman Absorption Ratio: fraction of total variance explained by top `n_components` eigenvectors."""
    if int(n_components) < 1:
        raise ValueError("n_components must be >= 1.")
    M = np.atleast_2d(np.asarray(cov_or_corr, dtype=np.float64))
    if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] == 0:
        raise ValueError("cov_or_corr must be a non-empty square 2D matrix.")
    M = 0.5 * (M + M.T)
    eigvals = np.linalg.eigvalsh(M)
    k = min(int(n_components), len(eigvals))
    tot = float(np.sum(np.maximum(eigvals, 0.0)))
    if tot <= 1e-12:
        return 0.0
    return float(np.sum(np.maximum(eigvals[-k:], 0.0))) / tot
