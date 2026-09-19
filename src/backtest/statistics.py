"""
Statistical significance testing for backtest results.
"""

import numpy as np
import scipy.stats as stats


def bootstrap_sharpe_test(returns_a, returns_b, n_boot=10000, seed=42):
    """
    Test if Sharpe Ratio of Strategy A is significantly different from B
    using paired block bootstrap (Ledoit & Wolf, 2008 style).

    Parameters
    ----------
    returns_a : pd.Series or np.ndarray — Daily returns of strategy A
    returns_b : pd.Series or np.ndarray — Daily returns of strategy B
    n_boot    : int — Number of bootstrap samples
    seed      : int — Random seed

    Returns
    -------
    p_value   : float — Two-sided p-value for H0: SR_A == SR_B
    """
    np.random.seed(seed)
    n = len(returns_a)
    
    # We use block bootstrap to preserve autocorrelation
    # Expected block length ~ 10 days
    p = 0.1 
    
    sr_diffs = []
    
    for _ in range(n_boot):
        # Generate block indices
        idx = []
        while len(idx) < n:
            block_start = np.random.randint(0, n)
            # Geometric distribution for block length
            block_len = np.random.geometric(p)
            block_idx = [(block_start + i) % n for i in range(block_len)]
            idx.extend(block_idx)
            
        idx = idx[:n]
        
        sample_a = returns_a.iloc[idx] if hasattr(returns_a, 'iloc') else returns_a[idx]
        sample_b = returns_b.iloc[idx] if hasattr(returns_b, 'iloc') else returns_b[idx]
        
        sr_a = sample_a.mean() / sample_a.std()
        sr_b = sample_b.mean() / sample_b.std()
        
        sr_diffs.append(sr_a - sr_b)
        
    sr_diffs = np.array(sr_diffs)
    
    # Actual difference
    actual_sr_a = returns_a.mean() / returns_a.std()
    actual_sr_b = returns_b.mean() / returns_b.std()
    actual_diff = actual_sr_a - actual_sr_b
    
    # P-value: how often does bootstrap diff cross zero?
    # Centered bootstrap distribution around 0
    centered_diffs = sr_diffs - actual_diff
    
    p_value = (np.abs(centered_diffs) >= np.abs(actual_diff)).mean()
    
    return p_value


def diebold_mariano_test(actual, pred_a, pred_b, h=1):
    """
    Diebold-Mariano test to compare forecast accuracy of two models.
    H0: Both models have same predictive accuracy.
    
    Parameters
    ----------
    actual : array-like — True values
    pred_a : array-like — Predictions from model A
    pred_b : array-like — Predictions from model B
    h      : int — Forecast horizon
    
    Returns
    -------
    dm_stat : float — DM test statistic
    p_value : float — P-value
    """
    actual = np.asarray(actual)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    
    # Loss differential (using squared error)
    e_a = actual - pred_a
    e_b = actual - pred_b
    
    d = e_a**2 - e_b**2
    mean_d = np.mean(d)
    
    # Autocovariance of d
    gamma = []
    for k in range(h):
        if k == 0:
            gamma.append(np.var(d))
        else:
            gamma.append(np.cov(d[k:], d[:-k])[0,1])
            
    # Variance of d bar
    var_d = gamma[0] + 2 * sum(gamma[1:])
    var_d /= len(d)
    
    if var_d == 0:
        return 0.0, 1.0
        
    dm_stat = mean_d / np.sqrt(var_d)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    
    return dm_stat, p_value
