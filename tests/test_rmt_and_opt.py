from __future__ import annotations

import numpy as np
import pytest
from rmt_turnover_opt import (
    absorption_ratio,
    compute_downside_semicovariance,
    denoise_covariance_mp,
    fwl_orthogonalize,
    solve_l1_semivariance_weights,
)


def test_fwl_strips_weighted_exposures_and_preserves_zero_mean_under_ridge() -> None:
    rng = np.random.default_rng(3)
    N = 300
    exposures = rng.standard_normal((N, 4))
    cap_weights = rng.uniform(0.5, 5.0, size=N)
    raw_signal = 1e6 + 1.8 * exposures[:, 0] - 0.9 * exposures[:, 2] + rng.standard_normal(N) * 0.2

    orth = fwl_orthogonalize(raw_signal, exposures, weights=cap_weights, ridge=1e-2)
    assert abs(float(np.sum(cap_weights * orth))) < 1e-8

    with pytest.raises(ValueError):
        fwl_orthogonalize(raw_signal, exposures, weights=np.zeros(N))


def test_mp_denoising_handles_single_asset_halted_stocks_and_strong_factor() -> None:
    rng = np.random.default_rng(12)
    T, N = 250, 50
    f1 = rng.standard_normal((T, 1))
    f2 = rng.standard_normal((T, 1))
    calm = 0.3 * f1 + rng.standard_normal((T, N))
    crisis = 3.0 * f1 + np.hstack([1.2 * f2] * 25 + [-1.2 * f2] * 25) + 0.35 * rng.standard_normal((T, N))

    cov_calm = denoise_covariance_mp(calm)
    cov_crisis = denoise_covariance_mp(crisis)
    assert np.all(np.linalg.eigvalsh(cov_calm) > 0.0)
    assert absorption_ratio(cov_crisis, 1) > absorption_ratio(cov_calm, 1) + 0.30

    # Zero-variance halted asset stays 0 variance without distorting active assets
    with_halt = calm.copy()
    with_halt[:, 0] = 0.0
    cov_halt = denoise_covariance_mp(with_halt)
    assert cov_halt[0, 0] == 0.0
    assert np.allclose(cov_halt[1:, 1:], denoise_covariance_mp(calm[:, 1:]))

    # N=1 single asset
    single = denoise_covariance_mp(rng.standard_normal((30, 1)))
    assert single.shape == (1, 1) and float(single[0, 0]) > 0.0

    with pytest.raises(ValueError):
        absorption_ratio(cov_calm, n_components=0)


def test_anisotropic_and_ill_conditioned_kkt_convergence_and_psd_guard() -> None:
    # Extreme 1e7 curvature anisotropy counterexample: asset 1 exact trade is +0.009
    S_aniso = np.diag([1e7, 1.0])
    sol_aniso = solve_l1_semivariance_weights(
        alpha=np.array([0.0, 0.01]),
        semicov=S_aniso,
        w_prev=np.zeros(2),
        tcost_kappa=0.001,
        risk_aversion=1.0,
        tol=1e-11,
    )
    assert sol_aniso.converged
    assert np.isclose(sol_aniso.trades[1], 0.009, atol=1e-11)
    assert sol_aniso.kkt_residual <= 1e-11

    # Ill-conditioned single-factor semicov (cond ~ 1e6) + active box bounds
    rng = np.random.default_rng(99)
    T, N = 300, 24
    f = rng.standard_normal((T, 1))
    rets = 0.03 * f + rng.normal(0.0, 0.003, size=(T, N))
    semicov = compute_downside_semicovariance(rets, ridge=1e-6)
    alpha = np.concatenate([rng.uniform(-0.0002, 0.0002, size=18), np.array([0.05, -0.05, 0.006, -0.006, 0.007, -0.007])])
    sol = solve_l1_semivariance_weights(alpha, semicov, np.zeros(N), tcost_kappa=0.0010, risk_aversion=3.0, max_abs_weight=0.10)
    assert sol.converged
    assert sol.kkt_residual <= 1e-9

    # Reject non-PSD matrix and 2D column-vector w_prev
    with pytest.raises(ValueError, match="positive semidefinite"):
        solve_l1_semivariance_weights(np.array([0.01, 0.01]), np.diag([-1.0, 1.0]), np.zeros(2), 0.001)
    with pytest.raises(ValueError):
        solve_l1_semivariance_weights(np.array([0.01, 0.01]), np.eye(2), np.zeros((2, 1)), 0.001)
