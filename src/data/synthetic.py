"""
Synthetic Monte Carlo data generator.

Reference: López de Prado (2016), Section 4 — "Numerical Example"
"""

import random
import numpy as np
import pandas as pd


def generate_synthetic_data(nObs=520, sLength=260, size0=5, size1=5,
                            mu0=0, sigma0=1e-2, sigma1F=0.25):
    """
    Generate synthetic return series with correlated structure and shocks.

    Parameters
    ----------
    nObs    : int   — Total observations (T=520, ~2 years weekly)
    sLength : int   — In-sample lookback (260)
    size0   : int   — Number of uncorrelated series (5)
    size1   : int   — Number of correlated series (5)
    mu0     : float — Mean of base returns (0)
    sigma0  : float — Std of base returns (1e-2)
    sigma1F : float — Correlation noise factor (0.25)

    Returns
    -------
    x    : np.ndarray of shape (nObs, size0 + size1)
    cols : list — Column indices used for correlation mapping
    """
    # 1) Uncorrelated base series
    x = np.random.normal(mu0, sigma0, size=(nObs, size0))

    # 2) Correlated series: Y_j = X_{c_j} + noise
    cols = [random.randint(0, size0 - 1) for _ in range(size1)]
    y = x[:, cols] + np.random.normal(0, sigma0 * sigma1F, size=(nObs, len(cols)))
    x = np.append(x, y, axis=1)

    # 3) Systemic shocks — simultaneous jumps on a correlated pair
    point = np.random.randint(sLength, nObs - 1, size=2)
    x[np.ix_(point, [cols[0], size0])] = np.array([[-.5, -.5], [2, 2]])

    # 4) Idiosyncratic shocks — isolated jump on single asset
    point = np.random.randint(sLength, nObs - 1, size=2)
    x[point, cols[-1]] = np.array([-.5, 2])

    return x, cols


def run_monte_carlo(n_iterations=10000, nObs=520, sLength=260,
                    size0=5, size1=5, mu0=0, sigma0=1e-2, sigma1F=0.25,
                    portfolio_fn_dict=None, seed=42):
    """
    Run Monte Carlo simulation comparing multiple portfolio strategies.

    Parameters
    ----------
    n_iterations    : int — Number of MC iterations
    portfolio_fn_dict : dict — {name: fn(cov, corr) -> weights}
    seed            : int — Random seed

    Returns
    -------
    results : pd.DataFrame — OOS variance per method per iteration
    """
    if portfolio_fn_dict is None:
        raise ValueError("Must provide portfolio_fn_dict")

    np.random.seed(seed)
    random.seed(seed)

    records = []

    for i in range(n_iterations):
        x, _ = generate_synthetic_data(nObs, sLength, size0, size1,
                                       mu0, sigma0, sigma1F)

        # In-sample / out-of-sample split
        x_in = x[:sLength]
        x_oos = x[sLength:]

        # Estimate covariance and correlation from in-sample
        cov_in = np.cov(x_in, rowvar=False)
        corr_in = np.corrcoef(x_in, rowvar=False)

        row = {'iteration': i}

        for name, fn in portfolio_fn_dict.items():
            try:
                w = fn(cov_in, corr_in)
                # OOS portfolio returns
                port_oos = x_oos @ w
                row[f'{name}_var'] = np.var(port_oos, ddof=1)
            except Exception:
                row[f'{name}_var'] = np.nan

        records.append(row)

        if (i + 1) % 1000 == 0:
            print(f'  MC iteration {i + 1}/{n_iterations}')

    return pd.DataFrame(records)
