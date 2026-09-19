"""
Market data ingestion and caching via yfinance.
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf


# Default universe
DEFAULT_TICKERS = [
    'AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL',  # Tech
    'JPM', 'BAC', 'CAT', 'BA',                  # Financials & Industrials
    'JNJ', 'PFE', 'PG', 'KO',                   # Defensive & Healthcare
    'XOM', 'CVX',                                 # Energy
    'SPY', 'QQQ', 'TLT', 'GLD', 'VNQ',          # Macro ETFs
]

DEFAULT_START = '2025-08-01'
DEFAULT_END = '2026-08-01'


def download_prices(tickers=None, start=None, end=None, cache_path=None):
    """
    Download adjusted close prices via yfinance.

    Parameters
    ----------
    tickers    : list of str — Ticker symbols (default: DEFAULT_TICKERS)
    start, end : str — Date range in 'YYYY-MM-DD' format
    cache_path : str or None — If set, cache to / load from this CSV path

    Returns
    -------
    prices : pd.DataFrame — Daily adjusted close prices (T × N)
    """
    tickers = tickers or DEFAULT_TICKERS
    start = start or DEFAULT_START
    end = end or DEFAULT_END

    # Try loading from cache
    if cache_path and os.path.exists(cache_path):
        prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        print(f'Loaded cached prices from {cache_path}: {prices.shape}')
        return prices

    print(f'Downloading {len(tickers)} tickers from {start} to {end}...')
    prices = yf.download(tickers, start=start, end=end,
                         auto_adjust=True, progress=False)['Close']

    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.get_level_values(-1)

    prices = prices.ffill().dropna()

    # Cache if path provided
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        prices.to_csv(cache_path)
        print(f'Cached prices to {cache_path}')

    print(f'Prices shape: {prices.shape}')
    print(f'Date range: {prices.index[0].date()} → {prices.index[-1].date()}')
    return prices


def compute_log_returns(prices):
    """
    Compute daily continuously-compounded (log) returns.

    R_t = ln(P_t / P_{t-1})
    """
    returns = np.log(prices / prices.shift(1)).dropna()
    return returns
