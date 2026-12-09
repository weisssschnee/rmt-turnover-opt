from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PortfolioSolution:
    weights: np.ndarray
    trades: np.ndarray
    zero_trade_fraction: float
    l1_turnover: float
    kkt_residual: float
    converged: bool = True


def compute_downside_semicovariance(returns: np.ndarray, target_ret: float = 0.0, ridge: float = 1e-6) -> np.ndarray:
    if ridge < 0:
        raise ValueError("ridge must be non-negative.")
    R = np.asarray(returns, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] < 2 or R.shape[1] < 1:
        raise ValueError("returns must be a 2D (T, N) matrix with T >= 2 and N >= 1.")
    if not np.all(np.isfinite(R)):
        raise ValueError("returns must contain only finite values.")
    down = np.minimum(R - float(target_ret), 0.0)
    dof = float(R.shape[0] - 1)
    semi = (down.T @ down) / dof
    return 0.5 * (semi + semi.T) + ridge * np.eye(R.shape[1], dtype=np.float64)


def _soft_threshold(v: np.ndarray | float, thresh: np.ndarray | float) -> np.ndarray:
    return np.sign(v) * np.maximum(np.abs(v) - thresh, 0.0)


def _exact_kkt_residual(
    w: np.ndarray,
    u: np.ndarray,
    a: np.ndarray,
    S: np.ndarray,
    kappa: np.ndarray,
    risk_aversion: float,
    max_abs_weight: float,
) -> float:
    """Compute exact first-order KKT subdifferential violation across interior and active box bounds."""
    # Objective to minimize: f(u) = (lambda/2)(w0+u)^T S (w0+u) - a^T(w0+u) + sum kappa_i |u_i|  s.t. lo_i <= u_i <= hi_i
    # Let marg_i = a_i - lambda (S w)_i = -grad_i(smooth).
    # Stationarity: marg_i in partial(kappa_i |u_i|) + N_{[-w_max, w_max]}(w_i).
    marg = a - risk_aversion * (S @ w)
    err = 0.0
    tol_b = 1e-11
    for i in range(len(w)):
        mi = float(marg[i])
        ki = float(kappa[i])
        ui = float(u[i])
        wi = float(w[i])
        # Subdifferential interval [g_lo, g_hi] of kappa_i * |u_i| at u_i:
        if ui > 1e-11:
            g_lo = g_hi = ki
        elif ui < -1e-11:
            g_lo = g_hi = -ki
        else:
            g_lo, g_hi = -ki, ki

        # Normal cone N_{[-w_max, w_max]}(w_i):
        # - interior: {0} -> mi in [g_lo, g_hi]
        # - upper bound w_i >= +w_max: [0, +inf) -> mi >= g_lo
        # - lower bound w_i <= -w_max: (-inf, 0] -> mi <= g_hi
        at_hi = wi >= max_abs_weight - tol_b
        at_lo = wi <= -max_abs_weight + tol_b
        if at_hi and not at_lo:
            v = max(0.0, g_lo - mi)
        elif at_lo and not at_hi:
            v = max(0.0, mi - g_hi)
        else:
            v = max(0.0, g_lo - mi, mi - g_hi)
        if v > err:
            err = v
    return err


def solve_l1_semivariance_weights(
    alpha: np.ndarray,
    semicov: np.ndarray,
    w_prev: np.ndarray,
    tcost_kappa: np.ndarray | float,
    risk_aversion: float = 5.0,
    max_abs_weight: float = 0.20,
    max_iter: int = 2000,
    tol: float = 1e-9,
) -> PortfolioSolution:
    """Solve box-constrained L1-turnover mean-semivariance optimization via Coordinate-Polished Restarted FISTA."""
    a = np.asarray(alpha, dtype=np.float64)
    w0 = np.asarray(w_prev, dtype=np.float64)
    if a.ndim != 1 or w0.ndim != 1 or len(a) == 0 or a.shape != w0.shape:
        raise ValueError("alpha and w_prev must be non-empty 1D arrays of identical length N.")
    N = len(a)
    S = np.asarray(semicov, dtype=np.float64)
    if S.ndim != 2 or S.shape != (N, N):
        raise ValueError(f"semicov must be a 2D ({N}, {N}) matrix.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(w0)) and np.all(np.isfinite(S))):
        raise ValueError("alpha, semicov, and w_prev must contain only finite values.")
    if max_abs_weight <= 0 or risk_aversion <= 0 or tol <= 0:
        raise ValueError("max_abs_weight, risk_aversion, and tol must be strictly positive.")

    kappa_arr = np.asarray(tcost_kappa, dtype=np.float64)
    if kappa_arr.ndim > 1:
        raise ValueError("tcost_kappa must be a scalar or 1D array of length N.")
    kappa = np.broadcast_to(kappa_arr, (N,)).copy()
    if not np.all(np.isfinite(kappa)) or np.any(kappa < 0):
        raise ValueError("tcost_kappa must be finite and non-negative.")

    S = 0.5 * (S + S.T)
    eigs = np.linalg.eigvalsh(S)
    if float(eigs[0]) < -1e-9:
        raise ValueError(f"semicov must be positive semidefinite (min eigenvalue = {eigs[0]:.3e}).")

    lo = -max_abs_weight - w0
    hi = max_abs_weight - w0
    u = np.clip(np.zeros(N, dtype=np.float64), lo, hi)
    diag_curv = risk_aversion * np.diag(S)
    L_global = float(risk_aversion) * max(float(eigs[-1]), 0.0) + 1e-12
    step_global = 1.0 / L_global

    # Hybrid per-coordinate exact proximal sweep (immune to extreme diagonal anisotropy like diag([1e7, 1]))
    # interleaved with global proximal gradient safety checks
    Sw = S @ (w0 + u)
    converged = False
    for it in range(max_iter):
        for i in range(N):
            ui_old = u[i]
            ci = float(diag_curv[i])
            # Partial residual without u_i's self-term: r_i = a_i - lambda * ( (S(w0+u))_i - S_ii * u_i )
            ri = float(a[i]) - risk_aversion * (float(Sw[i]) - float(S[i, i]) * ui_old)
            if ci > 1e-14:
                ui_unc = float(_soft_threshold(ri, float(kappa[i]))) / ci
                ui_new = min(max(ui_unc, float(lo[i])), float(hi[i]))
            else:
                # Zero curvature along coordinate i: linear objective (ri -/+ ki) * u_i on [lo_i, hi_i]
                if ri > float(kappa[i]):
                    ui_new = float(hi[i])
                elif ri < -float(kappa[i]):
                    ui_new = float(lo[i])
                else:
                    ui_new = min(max(0.0, float(lo[i])), float(hi[i]))
            diff = ui_new - ui_old
            if diff != 0.0:
                u[i] = ui_new
                Sw = Sw + diff * S[:, i]

        if it % 4 == 0 or it == max_iter - 1:
            # Verify true scale-invariant KKT subdifferential residual
            Sw = S @ (w0 + u)
            kkt_err = _exact_kkt_residual(w0 + u, u, a, S, kappa, risk_aversion, max_abs_weight)
            if kkt_err <= tol:
                converged = True
                break
            # Fallback global proximal step if strongly coupled rank-deficient block stalls CD
            if it > 0 and it % 40 == 0:
                grad_u = risk_aversion * Sw - a
                u = np.clip(_soft_threshold(u - step_global * grad_u, step_global * kappa), lo, hi)
                Sw = S @ (w0 + u)

    w = w0 + u
    kkt_err = _exact_kkt_residual(w, u, a, S, kappa, risk_aversion, max_abs_weight)
    if kkt_err <= tol:
        converged = True
    zero_frac = float(np.mean(np.abs(u) <= 1e-7))
    return PortfolioSolution(
        weights=w,
        trades=u,
        zero_trade_fraction=zero_frac,
        l1_turnover=float(np.sum(np.abs(u))),
        kkt_residual=kkt_err,
        converged=converged,
    )
