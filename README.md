# rmt-turnover-opt

[![CI](https://github.com/weisssschnee/rmt-turnover-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/weisssschnee/rmt-turnover-opt/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

Lightweight NumPy primitives for cross-sectional risk neutralization, random-matrix covariance cleaning, and turnover-penalized convex portfolio construction.

## Modules

- **`fwl_orthogonalize`**: Weighted Frisch-Waugh-Lovell residual projection $r_{\perp} = (I - X(X^\top W X)^{-1} X^\top W) r$ (with unpenalized intercept for exact zero weighted mean even under collinear sector dummies) before signal combination.
- **`denoise_covariance_mp` & `absorption_ratio`**: Marchenko-Pastur bulk eigenvalue shrinkage (with iterative Laloux noise-variance adjustment and zero-variance asset isolation) and Kritzman principal-component absorption ratio.
- **`solve_l1_semivariance_weights`**: Exact coordinate-proximal solver for box-constrained Mean-Downside-Semivariance optimization with $L_1$ linear transaction-cost penalties:
  $$\max_{\|\mathbf{w}\|_\infty \le w_{\max}} \; \hat{\boldsymbol{\alpha}}^\top \mathbf{w} - \frac{\lambda}{2} \mathbf{w}^\top \boldsymbol{\Sigma}_- \mathbf{w} - \sum_{i=1}^N \kappa_i |w_i - w_{i,0}|$$
  Satisfies the exact interior first-order KKT no-trade band condition ($|\hat{\alpha}_i - \lambda (\boldsymbol{\Sigma}_- \mathbf{w})_i| \le \kappa_i \implies \Delta w_i = 0$) and reports full interior + boundary KKT stationarity residuals.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q
```

```python
import numpy as np
from rmt_turnover_opt import compute_downside_semicovariance, solve_l1_semivariance_weights

rng = np.random.default_rng(42)
semicov = compute_downside_semicovariance(rng.normal(0.0, 0.015, size=(250, 8)))
alpha = np.array([0.0002, -0.0001, 0.0060, -0.0055, 0.0, 0.0003, -0.0002, 0.0070])
sol = solve_l1_semivariance_weights(alpha, semicov, w_prev=np.zeros(8), tcost_kappa=0.0010)
assert sol.converged and sol.kkt_residual < 1e-9
```
