"""
Walk-forward portfolio backtesting engine with transaction costs.
"""

import numpy as np
import pandas as pd


def run_walk_forward_backtest(returns_data, portfolio_fns, lookback=252,
                              cost_bps=10, rebalance_freq=21,
                              sentiment_data=None, vol_lookback=60):
    """
    Run walk-forward (rolling) backtest for multiple portfolio strategies.

    Parameters
    ----------
    returns_data   : pd.DataFrame — Daily log returns (T × N)
    portfolio_fns  : dict — {name: function(cov, corr, **kwargs) -> weights}
    lookback       : int — Days of history for covariance estimation
    cost_bps       : float — Transaction cost in basis points
    rebalance_freq : int — Days between rebalancing
    sentiment_data : dict — {strategy_name: pd.DataFrame of sentiment scores}
    vol_lookback   : int — Days for historical volatility (if using dynamic lambda)

    Returns
    -------
    backtest_results : pd.DataFrame — Cumulative returns of all strategies
    weight_history   : dict — {name: pd.DataFrame of weights over time}
    """
    n_days = len(returns_data)
    n_assets = returns_data.shape[1]

    # Initialize results
    strats = list(portfolio_fns.keys())
    port_returns = {s: np.zeros(n_days) for s in strats}
    weight_history = {s: pd.DataFrame(index=returns_data.index,
                                      columns=returns_data.columns,
                                      dtype=float) for s in strats}

    # Tracking weights to calculate turnover
    current_weights = {s: np.zeros(n_assets) for s in strats}
    cost_factor = cost_bps / 10000.0

    print(f'Starting backtest: {n_days} days, {n_assets} assets')
    print(f'Strategies: {", ".join(strats)}')
    print(f'Transaction cost: {cost_bps} bps, Rebalance freq: {rebalance_freq} days')

    # Main walk-forward loop
    for t in range(lookback, n_days):
        # 1. Rebalance step
        if (t - lookback) % rebalance_freq == 0:
            window_returns = returns_data.iloc[t - lookback:t]
            cov = window_returns.cov()
            corr = window_returns.corr()

            # For dynamic lambda
            current_vol = window_returns.values.std()
            if t > lookback + vol_lookback:
                vol_history = returns_data.iloc[t - lookback - vol_lookback:t].rolling(21).std().mean(axis=1).values
            else:
                vol_history = np.array([current_vol])

            # Compute new weights for each strategy
            for name, fn in portfolio_fns.items():
                kwargs = {'cov': cov, 'corr': corr}

                # Inject sentiment data if strategy requires it
                if sentiment_data and name in sentiment_data:
                    kwargs['sentiment_scores'] = sentiment_data[name].iloc[t]
                    kwargs['current_vol'] = current_vol
                    kwargs['vol_history'] = vol_history

                try:
                    new_w = fn(**kwargs)
                    if isinstance(new_w, pd.Series):
                        new_w = new_w.values
                except Exception as e:
                    print(f"  Warning: {name} failed at {returns_data.index[t].date()}: {e}")
                    new_w = current_weights[name]  # Hold previous weights

                # Calculate turnover and subtract cost from THIS day's return
                turnover = 0.5 * np.sum(np.abs(new_w - current_weights[name]))
                cost_penalty = turnover * cost_factor

                current_weights[name] = new_w
                weight_history[name].iloc[t] = new_w

                # Apply cost penalty
                port_returns[name][t] -= cost_penalty

        else:
            # Not rebalancing — forward fill weights
            for name in strats:
                weight_history[name].iloc[t] = current_weights[name]

        # 2. Portfolio return step
        daily_ret = returns_data.iloc[t].values
        for name in strats:
            # Return = w^T * r
            port_returns[name][t] += np.dot(current_weights[name], daily_ret)

            # Evolve weights based on daily returns (drift)
            # w_i(t+1) = w_i(t) * (1 + r_i) / sum(w * (1+r))
            gross_returns = 1.0 + daily_ret
            drifted = current_weights[name] * gross_returns
            total_value = np.sum(drifted)
            if total_value > 0:
                current_weights[name] = drifted / total_value

    # Format results
    res_df = pd.DataFrame(port_returns, index=returns_data.index)
    res_df = res_df.iloc[lookback:]  # Drop burn-in period

    return res_df, weight_history
