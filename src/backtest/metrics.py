"""
Portfolio performance metrics.
"""

import numpy as np
import pandas as pd


def compute_annualized_return(returns):
    """Annualized return from daily log returns."""
    return returns.mean() * 252


def compute_annualized_volatility(returns):
    """Annualized volatility from daily log returns."""
    return returns.std() * np.sqrt(252)


def compute_sharpe_ratio(returns, risk_free_rate=0.0):
    """Annualized Sharpe Ratio."""
    ann_ret = compute_annualized_return(returns)
    ann_vol = compute_annualized_volatility(returns)
    if ann_vol == 0:
        return 0.0
    return (ann_ret - risk_free_rate) / ann_vol


def compute_max_drawdown(returns):
    """
    Maximum Drawdown.
    """
    cum_ret = np.exp(returns.cumsum())
    running_max = np.maximum.accumulate(cum_ret)
    drawdowns = (cum_ret - running_max) / running_max
    return drawdowns.min()


def compute_herfindahl_index(weights):
    """
    Herfindahl-Hirschman Index (HHI) for concentration.
    1.0 = fully concentrated in one asset
    1/N = perfectly equally weighted
    """
    # Exclude NaNs and zeros
    w = weights[weights > 1e-8]
    if len(w) == 0:
        return np.nan
    return np.sum(w ** 2)


def compute_turnover(weight_history, rebalance_freq=21):
    """
    Average annualized turnover.
    Assumes weight_history contains NaN or forward-filled weights between rebalances.
    """
    w = weight_history.dropna(how='all')
    diffs = w.diff().abs().sum(axis=1) / 2.0  # One-sided turnover
    # Average turnover per rebalance period
    avg_rebalance_turnover = diffs[diffs > 1e-4].mean()
    if pd.isna(avg_rebalance_turnover):
        return 0.0

    # Annualize based on rebalance frequency
    rebalances_per_year = 252 / rebalance_freq
    return avg_rebalance_turnover * rebalances_per_year


def generate_performance_report(returns_df, weight_history_dict=None, risk_free_rate=0.0, rebalance_freq=21):
    """
    Generate a complete performance tear sheet for multiple strategies.

    Parameters
    ----------
    returns_df : pd.DataFrame — Daily returns for each strategy
    weight_history_dict : dict — (Optional) For HHI and turnover
    """
    metrics = []
    for col in returns_df.columns:
        ret = returns_df[col]
        row = {
            'Strategy': col,
            'Ann. Return': compute_annualized_return(ret),
            'Ann. Volatility': compute_annualized_volatility(ret),
            'Sharpe Ratio': compute_sharpe_ratio(ret, risk_free_rate),
            'Max Drawdown': compute_max_drawdown(ret),
        }

        if weight_history_dict and col in weight_history_dict:
            w_hist = weight_history_dict[col]
            row['Avg HHI (Concentration)'] = w_hist.apply(compute_herfindahl_index, axis=1).mean()
            row['Ann. Turnover'] = compute_turnover(w_hist, rebalance_freq)

        metrics.append(row)

    df = pd.DataFrame(metrics).set_index('Strategy')

    # Format output
    df['Ann. Return'] = df['Ann. Return'].map('{:.2%}'.format)
    df['Ann. Volatility'] = df['Ann. Volatility'].map('{:.2%}'.format)
    df['Sharpe Ratio'] = df['Sharpe Ratio'].map('{:.3f}'.format)
    df['Max Drawdown'] = df['Max Drawdown'].map('{:.2%}'.format)

    if 'Avg HHI (Concentration)' in df.columns:
        df['Avg HHI (Concentration)'] = df['Avg HHI (Concentration)'].map('{:.4f}'.format)
        df['Ann. Turnover'] = df['Ann. Turnover'].map('{:.2%}'.format)

    return df
