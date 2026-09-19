# ==========================================
# SENTIMENT-HRP MONOLITHIC COLAB SCRIPT
# ==========================================

from datetime import datetime, timedelta
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification, pipeline
)
import feedparser
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import random
import scipy.cluster.hierarchy as sch
import scipy.stats as stats
import seaborn as sns
import time
import torch
import yfinance as yf

import os
import shutil

# ==========================================
# CORE SRC CODE
# ==========================================

"""
Market data ingestion and caching via yfinance.
"""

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

"""
Synthetic Monte Carlo data generator.

Reference: López de Prado (2016), Section 4 — "Numerical Example"
"""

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

"""
Portfolio optimization engines.

Implements:
- HRP  (Hierarchical Risk Parity) — López de Prado (2016)
- IVP  (Inverse-Variance Portfolio)
- CLA  (Minimum-Variance via SLSQP)

Reference: López de Prado, M. (2016). Building Diversified Portfolios
           that Outperform Out-of-Sample. SSRN #2708678
"""

def correl_distance(corr):
    """
    Angular distance metric from correlation matrix.
    d(i,j) = sqrt(0.5 * (1 - rho_{i,j}))
    """
    return ((1 - corr) / 2.0) ** 0.5

def get_quasi_diag(link):
    """
    Quasi-diagonalize the covariance matrix by unpacking the linkage tree.
    Returns the sorted list of original asset indices.
    """
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    num_items = link[-1, 3]

    while sort_ix.max() >= num_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= num_items]
        i = df0.index
        j = df0.values - num_items
        sort_ix[i] = link[j, 0]
        df0 = pd.Series(link[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, df0])
        sort_ix = sort_ix.sort_index()
        sort_ix.index = range(sort_ix.shape[0])

    return sort_ix.tolist()

def get_cluster_var(cov, cluster_items):
    """
    Compute cluster variance using IVP weights within the cluster.
    V_cluster = w_ivp^T @ Cov_cluster @ w_ivp
    """
    cov_slice = cov.iloc[cluster_items, cluster_items]
    w = get_ivp_weights(cov_slice)
    return (w @ cov_slice @ w).item()

def get_rec_bipart(cov, sort_ix):
    """
    Recursive bisection to allocate portfolio weights.
    Top-down split of the quasi-diagonalized ordering.
    """
    w = pd.Series(1.0, index=sort_ix)
    c_items = [sort_ix]

    while len(c_items) > 0:
        c_items = [
            i[j:k]
            for i in c_items
            for j, k in ((0, len(i) // 2), (len(i) // 2, len(i)))
            if len(i) > 1
        ]
        for i in range(0, len(c_items), 2):
            c_var0 = get_cluster_var(cov, c_items[i])
            c_var1 = get_cluster_var(cov, c_items[i + 1])
            alpha = 1 - c_var0 / (c_var0 + c_var1)
            w[c_items[i]] *= alpha
            w[c_items[i + 1]] *= 1 - alpha

    return w

def compute_hrp_weights(cov, corr=None):
    """
    Full HRP pipeline: Distance → Clustering → Quasi-Diag → Recursive Bisection.

    Parameters
    ----------
    cov  : pd.DataFrame or np.ndarray — Covariance matrix (N × N)
    corr : pd.DataFrame or np.ndarray or None — Correlation matrix
           (computed from cov if None)

    Returns
    -------
    weights : pd.Series or np.ndarray — Portfolio weights summing to 1
    """
    if isinstance(cov, np.ndarray):
        cov = pd.DataFrame(cov)

    if corr is None:
        # Derive correlation from covariance
        std = np.sqrt(np.diag(cov.values))
        corr = cov.values / np.outer(std, std)
        corr = pd.DataFrame(corr, index=cov.index, columns=cov.columns)

    if isinstance(corr, np.ndarray):
        corr = pd.DataFrame(corr)

    # Stage 1: Tree Clustering
    dist = correl_distance(corr)
    dist_condensed = squareform(dist.values, checks=False)
    link = sch.linkage(dist_condensed, 'single')

    # Stage 2: Quasi-Diagonalization
    sort_ix = get_quasi_diag(link)
    sort_ix = [int(x) for x in sort_ix]

    # Stage 3: Recursive Bisection
    weights = get_rec_bipart(cov, sort_ix)

    # Reorder to original index
    weights = weights.sort_index()
    if hasattr(cov, 'columns'):
        weights.index = cov.columns
    return weights

def get_ivp_weights(cov):
    """
    Inverse-Variance Portfolio: w_i = (1/sigma_i^2) / sum(1/sigma_j^2)

    Ignores all off-diagonal correlations. Simple risk-parity baseline.
    """
    if isinstance(cov, pd.DataFrame):
        diag = np.diag(cov.values)
    else:
        diag = np.diag(cov)

    ivp = 1.0 / diag
    ivp /= ivp.sum()

    if isinstance(cov, pd.DataFrame):
        return pd.Series(ivp, index=cov.index)
    return ivp

def compute_ivp_weights(cov, corr=None):
    """IVP wrapper matching the common interface: fn(cov, corr) -> weights."""
    return get_ivp_weights(cov)

def compute_cla_weights(cov, corr=None):
    """
    Minimum-Variance Portfolio via SLSQP.

    min_w  w^T V w
    s.t.   sum(w) = 1,  0 <= w_i <= 1

    Parameters
    ----------
    cov  : pd.DataFrame or np.ndarray — Covariance matrix (N × N)
    corr : ignored (kept for common interface)

    Returns
    -------
    weights : pd.Series or np.ndarray — Portfolio weights
    """
    if isinstance(cov, pd.DataFrame):
        cov_arr = cov.values
        index = cov.index
    else:
        cov_arr = cov
        index = None

    n = cov_arr.shape[0]
    w0 = np.ones(n) / n

    def objective(w):
        return w @ cov_arr @ w

    def gradient(w):
        return 2.0 * cov_arr @ w

    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * n

    result = minimize(
        objective, w0, method='SLSQP', jac=gradient,
        bounds=bounds, constraints=constraints,
        options={'ftol': 1e-12, 'maxiter': 1000}
    )

    w = result.x
    w[w < 1e-8] = 0.0
    w /= w.sum()

    if index is not None:
        return pd.Series(w, index=index)
    return w

"""
Sentiment-Conditioned HRP.

Extends baseline HRP with a sentiment-based multiplicative tilt,
panic threshold mechanism, and optional regime-aware dynamic lambda.
"""

def dynamic_lambda(current_vol, vol_history, base_lambda=0.3):
    """
    Regime-aware sentiment sensitivity.

    Increases lambda in high-vol regimes (sentiment more informative during crises),
    decreases in low-vol regimes (momentum dominates in calm markets).

    Parameters
    ----------
    current_vol  : float — Current period volatility
    vol_history  : np.ndarray — Historical volatility values
    base_lambda  : float — Base sensitivity parameter

    Returns
    -------
    adjusted_lambda : float — Regime-adjusted lambda in [0, 1]
    """
    vol_percentile = (vol_history < current_vol).mean()

    if vol_percentile > 0.75:      # High vol regime — sentiment matters more
        return min(base_lambda * 1.5, 1.0)
    elif vol_percentile < 0.25:    # Low vol regime — reduce sensitivity
        return base_lambda * 0.5
    return base_lambda

def compute_sentiment_hrp_weights(cov, corr=None, sentiment_scores=None,
                                  lam=0.3, panic_threshold=-0.5,
                                  panic_factor=0.1,
                                  use_dynamic_lambda=False,
                                  current_vol=None, vol_history=None):
    """
    Sentiment-Conditioned HRP: HRP weights with sentiment-based tilt.

    Steps:
    1. Compute baseline HRP weights
    2. Apply multiplicative sentiment tilt: w_i *= (1 + lambda * s_i)
    3. Apply panic threshold: if s_i < tau, w_i *= delta_panic
    4. Re-normalize to sum to 1

    Parameters
    ----------
    cov              : pd.DataFrame — Covariance matrix
    corr             : pd.DataFrame or None — Correlation matrix
    sentiment_scores : pd.Series or np.ndarray — Per-asset sentiment in [-1, +1]
    lam              : float — Sentiment sensitivity (default 0.3)
    panic_threshold  : float — Panic cutoff (default -0.5)
    panic_factor     : float — Weight reduction on panic (default 0.1 = 90% cut)
    use_dynamic_lambda : bool — Whether to use regime-aware lambda
    current_vol      : float — Current portfolio vol (for dynamic lambda)
    vol_history      : np.ndarray — Historical vol values (for dynamic lambda)

    Returns
    -------
    weights : pd.Series — Sentiment-adjusted portfolio weights
    """
    # Step 1: Baseline HRP
    w_hrp = compute_hrp_weights(cov, corr)

    if sentiment_scores is None:
        return w_hrp

    # Ensure alignment
    if isinstance(sentiment_scores, pd.Series):
        sentiment_scores = sentiment_scores.reindex(w_hrp.index).fillna(0)
    elif isinstance(sentiment_scores, np.ndarray):
        sentiment_scores = pd.Series(sentiment_scores, index=w_hrp.index)

    # Step 2: Dynamic lambda if requested
    effective_lam = lam
    if use_dynamic_lambda and current_vol is not None and vol_history is not None:
        effective_lam = dynamic_lambda(current_vol, vol_history, lam)

    # Step 3: Multiplicative tilt
    w_adj = w_hrp.copy()
    for i in w_adj.index:
        s_i = sentiment_scores[i]

        if s_i < panic_threshold:
            # Panic: severe weight cut
            w_adj[i] = w_hrp[i] * panic_factor
        else:
            # Normal tilt
            w_adj[i] = w_hrp[i] * (1 + effective_lam * s_i)

    # Step 4: Ensure non-negative and re-normalize
    w_adj = w_adj.clip(lower=0)
    w_adj /= w_adj.sum()

    return w_adj

"""
Financial news fetching from multiple sources.

Supports:
  - Finnhub API (company news, ticker-mapped, good historical coverage)
  - Alpha Vantage News Sentiment API (news with pre-scored sentiment)
  - Google News RSS (free, no key needed, limited history)

API keys are read from environment variables:
  export FINNHUB_API_KEY="your_key"
  export ALPHA_VANTAGE_API_KEY="your_key"
"""

try:
    import finnhub
    HAS_FINNHUB = True
except ImportError:
    HAS_FINNHUB = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

def fetch_finnhub_news(ticker, start_date, end_date, api_key=None, delay=1.0):
    """
    Fetch company news from Finnhub API.
    Free tier: 60 calls/minute. Chunks by month to stay within limits.
    """
    if not HAS_FINNHUB:
        raise ImportError("pip install finnhub-python")

    api_key = api_key or os.environ.get('FINNHUB_API_KEY')
    if not api_key:
        raise ValueError("Set FINNHUB_API_KEY env variable or pass api_key.")

    client = finnhub.Client(api_key=api_key)
    all_news = []

    current = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')

    while current < end:
        chunk_end = min(current + timedelta(days=30), end)
        try:
            news = client.company_news(
                ticker,
                _from=current.strftime('%Y-%m-%d'),
                to=chunk_end.strftime('%Y-%m-%d')
            )
            for item in news:
                all_news.append({
                    'date': datetime.fromtimestamp(item.get('datetime', 0)),
                    'ticker': ticker,
                    'headline': item.get('headline', ''),
                    'summary': item.get('summary', ''),
                    'source': item.get('source', ''),
                    'url': item.get('url', ''),
                    'api': 'finnhub',
                })
        except Exception as e:
            print(f'  Warning: Finnhub error for {ticker} '
                  f'{current.date()}-{chunk_end.date()}: {e}')

        current = chunk_end + timedelta(days=1)
        time.sleep(delay)

    df = pd.DataFrame(all_news)
    if not df.empty:
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
    return df

def fetch_alphavantage_news(ticker, start_date=None, end_date=None,
                            api_key=None, limit=200):
    """
    Fetch news from Alpha Vantage News Sentiment API.
    Free tier: 25 calls/day — use judiciously.
    """
    if not HAS_REQUESTS:
        raise ImportError("pip install requests")

    api_key = api_key or os.environ.get('ALPHA_VANTAGE_API_KEY')
    if not api_key:
        raise ValueError("Set ALPHA_VANTAGE_API_KEY env variable.")

    url = 'https://www.alphavantage.co/query'
    params = {
        'function': 'NEWS_SENTIMENT',
        'tickers': ticker,
        'limit': limit,
        'apikey': api_key,
    }
    if start_date:
        params['time_from'] = start_date.replace('-', '') + 'T0000'
    if end_date:
        params['time_to'] = end_date.replace('-', '') + 'T2359'

    all_news = []
    try:
        resp = requests.get(url, params=params)
        data = resp.json()
        for item in data.get('feed', []):
            ticker_score, ticker_label = 0.0, 'Neutral'
            for ts in item.get('ticker_sentiment', []):
                if ts.get('ticker', '') == ticker:
                    ticker_score = float(ts.get('ticker_sentiment_score', 0))
                    ticker_label = ts.get('ticker_sentiment_label', 'Neutral')
                    break
            all_news.append({
                'date': pd.to_datetime(item.get('time_published', ''),
                                       format='%Y%m%dT%H%M%S', errors='coerce'),
                'ticker': ticker,
                'headline': item.get('title', ''),
                'summary': item.get('summary', ''),
                'source': item.get('source', ''),
                'url': item.get('url', ''),
                'av_sentiment_score': ticker_score,
                'av_sentiment_label': ticker_label,
                'api': 'alphavantage',
            })
    except Exception as e:
        print(f'  Warning: Alpha Vantage error for {ticker}: {e}')

    df = pd.DataFrame(all_news)
    if not df.empty:
        df = df.dropna(subset=['date']).sort_values('date').reset_index(drop=True)
    return df

def fetch_rss_news(ticker, max_items=50):
    """Fetch recent headlines via Google/Yahoo RSS. No API key needed."""
    urls = [
        f'https://news.google.com/rss/search?q={ticker}+stock&hl=en-US&gl=US&ceid=US:en',
        f'https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US',
    ]
    all_news = []
    for url in urls:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:max_items]:
                title = entry.get('title', '')
                if title and len(title) > 10:
                    all_news.append({
                        'date': pd.to_datetime(entry.get('published', ''),
                                               errors='coerce'),
                        'ticker': ticker,
                        'headline': title,
                        'source': 'rss',
                        'url': entry.get('link', ''),
                        'api': 'rss',
                    })
        except Exception:
            continue

    df = pd.DataFrame(all_news)
    if not df.empty:
        df = df.dropna(subset=['date']).sort_values('date').reset_index(drop=True)
    return df

def fetch_news_batch(tickers, start_date, end_date, source='finnhub',
                     api_key=None, cache_path=None, delay=1.0):
    """
    Fetch news for multiple tickers. Caches to CSV for reproducibility.

    Parameters
    ----------
    tickers    : list of str
    source     : 'finnhub', 'alphavantage', or 'rss'
    cache_path : str or None — If set, cache to / load from this CSV
    """
    if cache_path and os.path.exists(cache_path):
        df = pd.read_csv(cache_path, parse_dates=['date'])
        print(f'Loaded {len(df)} cached news items from {cache_path}')
        return df

    fetcher = {
        'finnhub': lambda t: fetch_finnhub_news(t, start_date, end_date,
                                                 api_key=api_key, delay=delay),
        'alphavantage': lambda t: fetch_alphavantage_news(t, start_date, end_date,
                                                           api_key=api_key),
        'rss': lambda t: fetch_rss_news(t),
    }

    if source not in fetcher:
        raise ValueError(f"Unknown source: {source}. Use: {list(fetcher.keys())}")

    all_dfs = []
    for i, ticker in enumerate(tickers):
        print(f'  [{i+1}/{len(tickers)}] {source} -> {ticker}...', end='')
        df = fetcher[source](ticker)
        print(f' {len(df)} articles')
        all_dfs.append(df)

    result = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()

    if cache_path and not result.empty:
        os.makedirs(os.path.dirname(cache_path) or '.', exist_ok=True)
        result.to_csv(cache_path, index=False)
        print(f'Cached {len(result)} news items -> {cache_path}')

    return result

"""
Multi-model sentiment analysis support.

Provides a unified interface for loading and running inference with
multiple sentiment models. Supports:
  - ProsusAI/finbert          (FinBERT — classification)
  - yiyanghkust/finbert-tone  (FinBERT-tone — classification)
  - cardiffnlp/twitter-roberta-base-sentiment-latest (Twitter-RoBERTa)

Each model is wrapped to produce a continuous sentiment score in [-1, +1].
"""

SUPPORTED_MODELS = {
    'finbert': {
        'hf_name': 'ProsusAI/finbert',
        'label_map': {'positive': 1, 'negative': -1, 'neutral': 0},
        'description': 'FinBERT — BERT fine-tuned on TRC2 financial corpus, '
                       '3-class classification (Araci, 2019)',
    },
    'finbert-tone': {
        'hf_name': 'yiyanghkust/finbert-tone',
        'label_map': {'Positive': 1, 'Negative': -1, 'Neutral': 0},
        'description': 'FinBERT-tone — BERT fine-tuned on analyst reports, '
                       '3-class classification (Huang et al., 2020)',
    },
    'twitter-roberta': {
        'hf_name': 'cardiffnlp/twitter-roberta-base-sentiment-latest',
        'label_map': {'positive': 1, 'negative': -1, 'neutral': 0},
        'description': 'Twitter-RoBERTa — RoBERTa fine-tuned on ~124M tweets, '
                       '3-class sentiment (Loureiro et al., 2022)',
    },
}

def get_device():
    """Detect best available compute device."""
    if torch.backends.mps.is_available():
        return 'mps'
    elif torch.cuda.is_available():
        return 'cuda'
    return 'cpu'

class SentimentModel:
    """
    Unified sentiment model wrapper.

    Loads any supported model and provides a common interface for
    computing continuous sentiment scores in [-1, +1].
    """

    def __init__(self, model_key='finbert', device=None):
        """
        Parameters
        ----------
        model_key : str — Key from SUPPORTED_MODELS
        device    : str or None — 'cuda', 'mps', 'cpu', or auto-detect
        """
        if model_key not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unknown model '{model_key}'. "
                f"Supported: {list(SUPPORTED_MODELS.keys())}"
            )

        self.model_key = model_key
        self.config = SUPPORTED_MODELS[model_key]
        self.device = device or get_device()

        hf_name = self.config['hf_name']
        print(f'Loading {self.config["description"]}...')
        print(f'  HuggingFace: {hf_name}')
        print(f'  Device: {self.device}')

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(hf_name)
        except ValueError:
            # transformers AutoTokenizer sometimes ignores use_fast=False
            # if the config forces it. We instantiate the slow classes explicitly.
            from transformers import BertTokenizer, RobertaTokenizer
            if 'roberta' in hf_name.lower():
                self.tokenizer = RobertaTokenizer.from_pretrained(hf_name)
            else:
                self.tokenizer = BertTokenizer.from_pretrained(hf_name)
        if 'finbert-tone' in hf_name:
            from transformers import BertForSequenceClassification
            self.model = BertForSequenceClassification.from_pretrained(hf_name)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(hf_name)
        self.model.eval()
        self.model.to(self.device)

        self.pipeline = pipeline(
            'sentiment-analysis',
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
            top_k=None,
        )

        print(f'  ✓ Model loaded successfully.')

    def score_texts(self, texts, batch_size=32):
        """
        Score a list of texts, returning continuous sentiment in [-1, +1].

        The continuous score is computed as:
            s = sum(label_sign * probability) for each class

        For a 3-class model: s = P(positive) - P(negative)
        (neutral contributes 0)

        Parameters
        ----------
        texts      : list of str — Input sentences/headlines
        batch_size : int — Inference batch size

        Returns
        -------
        scores  : np.ndarray — Continuous scores in [-1, +1], shape (len(texts),)
        details : list of dict — Full probability breakdown per text
        """
        if len(texts) == 0:
            return np.array([]), []

        label_map = self.config['label_map']
        scores = []
        details = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            results = self.pipeline(batch, truncation=True, max_length=512)

            for result in results:
                probs = {}
                continuous_score = 0.0

                for item in result:
                    label = item['label']
                    prob = item['score']
                    probs[label] = prob

                    # Map label to sign and accumulate
                    if label in label_map:
                        continuous_score += label_map[label] * prob

                scores.append(continuous_score)
                details.append(probs)

        return np.array(scores), details

    def score_single(self, text):
        """Score a single text string."""
        scores, details = self.score_texts([text])
        return scores[0], details[0]

    def classify_texts(self, texts, batch_size=32):
        """
        Classify texts and return predicted labels (argmax).

        Parameters
        ----------
        texts : list of str

        Returns
        -------
        predicted_labels : list of str — Predicted class labels
        """
        if len(texts) == 0:
            return []

        predicted = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            results = self.pipeline(batch, truncation=True, max_length=512)
            for result in results:
                best = max(result, key=lambda x: x['score'])
                predicted.append(best['label'])

        return predicted

    def __repr__(self):
        return f"SentimentModel('{self.model_key}', device='{self.device}')"

"""
Sentiment aggregation and processing.

Takes raw text or pre-fetched news DataFrames, scores them
using a selected model, and aggregates them into daily ticker sentiment.
"""

def score_news_dataframe(news_df, model_key='finbert', batch_size=32):
    """
    Score a DataFrame of news articles using a sentiment model.

    Parameters
    ----------
    news_df   : pd.DataFrame — Must contain 'headline' column
    model_key : str — Model key from SUPPORTED_MODELS
    batch_size: int — Inference batch size

    Returns
    -------
    scored_df : pd.DataFrame — Copy of news_df with 'sentiment_score' added
    """
    if news_df is None or news_df.empty:
        return pd.DataFrame()

    if 'headline' not in news_df.columns:
        raise ValueError("news_df must contain 'headline' column")

    model = SentimentModel(model_key=model_key)
    texts = news_df['headline'].tolist()

    print(f'Scoring {len(texts)} headlines with {model_key}...')
    scores, details = model.score_texts(texts, batch_size=batch_size)

    scored_df = news_df.copy()
    scored_df['sentiment_score'] = scores
    return scored_df

def aggregate_daily_sentiment(scored_df, target_index=None):
    """
    Aggregate individual article scores into daily ticker sentiment.
    s_{i,t} = mean(scores for ticker i on day t)

    If a ticker has no news on a day, it forward-fills the previous day's score.
    If no previous score, it defaults to 0 (neutral).

    Parameters
    ----------
    scored_df    : pd.DataFrame — Must contain 'date', 'ticker', 'sentiment_score'
    target_index : pd.DatetimeIndex — The trading days to align to (e.g. from prices)

    Returns
    -------
    daily_sent   : pd.DataFrame — T × N DataFrame of continuous scores in [-1, 1]
    """
    if scored_df.empty:
        return pd.DataFrame()

    df = scored_df.copy()
    df['date'] = pd.to_datetime(df['date']).dt.normalize()

    # Aggregate by date and ticker (mean score)
    daily = df.groupby(['date', 'ticker'])['sentiment_score'].mean().unstack(level=1)

    if target_index is not None:
        # Reindex to trading days and forward fill
        daily = daily.reindex(target_index).ffill().fillna(0.0)
    else:
        # Just forward fill on calendar days
        all_days = pd.date_range(start=daily.index.min(), end=daily.index.max(), freq='D')
        daily = daily.reindex(all_days).ffill().fillna(0.0)

    # Ensure scores stay in bounds just in case
    daily = daily.clip(lower=-1.0, upper=1.0)
    return daily

def get_historical_sentiment_proxy(returns_df, lookback_short=5, lookback_long=60,
                                  noise_std=0.15, seed=42):
    """
    Generate the old synthetic historical sentiment proxy for comparison.
    (This is the circular-reasoning proxy to be replaced by real news).
    """
    np.random.seed(seed)
    momentum = returns_df.rolling(lookback_short).sum()
    vol_short = returns_df.rolling(lookback_short).std()
    vol_long = returns_df.rolling(lookback_long).std()
    vol_regime = -(vol_short / vol_long - 1)
    rank_signal = momentum.rank(axis=1, pct=True) * 2 - 1

    raw_signal = (
        0.35 * np.tanh(momentum / momentum.std() * 2) +
        0.25 * np.tanh(vol_regime) +
        0.20 * rank_signal +
        0.20 * np.random.normal(0, noise_std, size=returns_df.shape)
    )

    sentiment_df = np.tanh(raw_signal + 0.05)
    sentiment_df = pd.DataFrame(sentiment_df, index=returns_df.index, columns=returns_df.columns)
    sentiment_df = sentiment_df.dropna()

    return sentiment_df

"""
Walk-forward portfolio backtesting engine with transaction costs.
"""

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
            current_vol = window_returns.std(axis=0).mean()
            if t > lookback + vol_lookback:
                vol_history = returns_data.iloc[t - lookback - vol_lookback:t].rolling(21).std().mean(axis=1).values
            else:
                vol_history = np.array([current_vol])

            # Compute new weights for each strategy
            for name, fn in portfolio_fns.items():
                kwargs = {'cov': cov, 'corr': corr}

                # Inject sentiment data if strategy requires it
                if sentiment_data and name in sentiment_data:
                    # Use a 21-day rolling average of sentiment up to day t-1 to smooth noise and avoid lookahead bias
                    start_idx = max(0, t - 21)
                    kwargs['sentiment_scores'] = sentiment_data[name].iloc[start_idx:t].mean()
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

"""
Portfolio performance metrics.
"""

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

"""
Statistical significance testing for backtest results.
"""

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

"""
Visualization functions for portfolio and sentiment analysis.
"""

plt.style.use('seaborn-v0_8-whitegrid')

sns.set_context("paper", font_scale=1.2)

def plot_cumulative_returns(returns_df, title="Portfolio Cumulative Returns", save_path=None):
    """Plot cumulative returns for multiple strategies."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    cum_returns = np.exp(returns_df.cumsum())
    
    for col in cum_returns.columns:
        if 'Sentiment' in col or 'HRP-Sent' in col:
            ax.plot(cum_returns.index, cum_returns[col], label=col, linewidth=2.5)
        else:
            ax.plot(cum_returns.index, cum_returns[col], label=col, linewidth=1.5, alpha=0.8)
            
    ax.set_title(title, fontweight='bold')
    ax.set_ylabel('Cumulative Wealth (Log Scale)')
    ax.set_yscale('log')
    ax.legend(loc='best', frameon=True)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()

def plot_drawdowns(returns_df, title="Portfolio Drawdowns", save_path=None):
    """Plot drawdowns over time."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    cum_returns = np.exp(returns_df.cumsum())
    running_max = np.maximum.accumulate(cum_returns)
    drawdowns = (cum_returns - running_max) / running_max
    
    for col in drawdowns.columns:
        if 'Sentiment' in col or 'HRP-Sent' in col:
            ax.plot(drawdowns.index, drawdowns[col], label=col, linewidth=2.0)
        else:
            ax.plot(drawdowns.index, drawdowns[col], label=col, linewidth=1.0, alpha=0.6)
            
    ax.set_title(title, fontweight='bold')
    ax.set_ylabel('Drawdown')
    
    # Format y-axis as percentage
    vals = ax.get_yticks()
    ax.set_yticklabels(['{:,.0%}'.format(x) for x in vals])
    
    ax.legend(loc='lower left', frameon=True)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()

def plot_weight_heatmap(weight_history, title="Portfolio Weight Evolution", save_path=None):
    """Plot heatmap of portfolio weights over time."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Resample to monthly for cleaner visualization if too many days
    if len(weight_history) > 252:
        w_plot = weight_history.resample('M').last()
    else:
        w_plot = weight_history
        
    sns.heatmap(w_plot.T, cmap='YlGnBu', ax=ax, cbar_kws={'label': 'Weight'})
    
    ax.set_title(title, fontweight='bold')
    ax.set_ylabel('Asset')
    ax.set_xlabel('Date')
    
    # Format x-axis dates
    if hasattr(w_plot.index, 'strftime'):
        ax.set_xticklabels([d.strftime('%Y-%m') for d in w_plot.index])
        
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()

def plot_sentiment_distribution(sentiment_scores, title="Sentiment Score Distribution", save_path=None):
    """Plot distribution of continuous sentiment scores."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    sns.histplot(sentiment_scores, bins=50, kde=True, ax=ax, color='teal')
    
    ax.axvline(0, color='red', linestyle='--', alpha=0.7)
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel('Sentiment Score [-1, 1]')
    ax.set_ylabel('Frequency')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()

# ==========================================
# EXECUTION PIPELINE
# ==========================================

if __name__ == '__main__':
    # Clone the repo
    
    # Install dependencies

    # Set API keys (paste yours here)
    import os
    os.environ['FINNHUB_API_KEY'] = 'da8t7qpr01qvfj5tocagda8t7qpr01qvfj5tocb0'  # Replace with your key
    os.environ['ALPHA_VANTAGE_API_KEY'] = 'MDDLOPYZZ68EXEKF'  # Replace with your key
    
    # Create output directories
    os.makedirs('data/news', exist_ok=True)
    os.makedirs('data/prices', exist_ok=True)
    os.makedirs('output/models/finbert', exist_ok=True)
    os.makedirs('output/models/finbert_tone', exist_ok=True)
    os.makedirs('output/models/twitter_roberta', exist_ok=True)
    os.makedirs('output/backtest', exist_ok=True)
    os.makedirs('output/sensitivity', exist_ok=True)

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    
    plt.style.use('seaborn-v0_8-whitegrid')
    print('All imports loaded.')

    prices = download_prices(cache_path='data/prices/market_prices_1yr.csv')
    returns = compute_log_returns(prices)
    trading_days = prices.index
    print(f'Returns: {returns.shape}, from {returns.index[0].date()} to {returns.index[-1].date()}')

    news_df = fetch_news_batch(
        tickers=DEFAULT_TICKERS,
        start_date=DEFAULT_START,
        end_date=DEFAULT_END,
        source='finnhub',
        cache_path='data/news/finnhub_1yr.csv'
    )
    print(f'Total articles: {len(news_df)}')
    print(f'Articles per ticker:\n{news_df["ticker"].value_counts()}')

    model_keys = ['finbert', 'finbert-tone', 'twitter-roberta']
    output_dirs = ['finbert', 'finbert_tone', 'twitter_roberta']
    sentiments = {}
    
    for model_key, out_dir in zip(model_keys, output_dirs):
        print(f'\n{"="*60}')
        print(f'  Scoring with: {model_key}')
        print(f'{"="*60}')
        
        scored = score_news_dataframe(news_df, model_key=model_key, batch_size=64)
        scored.to_csv(f'output/models/{out_dir}/scored_news.csv', index=False)
        
        daily = aggregate_daily_sentiment(scored, target_index=trading_days)
        daily.to_csv(f'output/models/{out_dir}/daily_sentiment_matrix.csv')
        sentiments[out_dir] = daily
        
        print(f'  Done. Daily matrix shape: {daily.shape}')
    
    print(f'\nAll 3 models scored successfully!')

    labels = {'finbert': 'FinBERT (ProsusAI)', 'finbert_tone': 'FinBERT-tone', 'twitter_roberta': 'Twitter-RoBERTa'}
    colors = {'finbert': '#2196F3', 'finbert_tone': '#FF9800', 'twitter_roberta': '#4CAF50'}
    
    fig, ax = plt.subplots(figsize=(10, 5))
    stats_rows = []
    
    for name, df in sentiments.items():
        scores = df.values.flatten()
        scores = scores[scores != 0]
        ax.hist(scores, bins=60, alpha=0.5, label=labels[name], color=colors[name], density=True)
        stats_rows.append({
            'Model': labels[name], 'Mean': f'{scores.mean():.4f}', 'Std': f'{scores.std():.4f}',
            'Min': f'{scores.min():.4f}', 'Max': f'{scores.max():.4f}',
            '% Positive': f'{(scores > 0).mean():.2%}', '% Negative': f'{(scores < 0).mean():.2%}',
        })
    
    ax.axvline(0, color='red', linestyle='--', alpha=0.5)
    ax.set_title('Sentiment Score Distribution: All 3 Models', fontweight='bold')
    ax.set_xlabel('Continuous Score [-1, 1]')
    ax.legend()
    plt.tight_layout()
    plt.savefig('output/backtest/model_comparison_distributions.png', dpi=300)
    plt.show()
    
    stats_df = pd.DataFrame(stats_rows).set_index('Model')
    display(stats_df)
    stats_df.to_csv('output/backtest/model_score_statistics.csv')

    best_model = max(sentiments.keys(),
                     key=lambda k: sentiments[k].values[sentiments[k].values != 0].std())
    
    print(f'Selected model: {labels[best_model]}')
    selected_sentiment = sentiments[best_model].reindex(returns.index).ffill().fillna(0)

    def hrp_fn(cov, corr, **kw): return compute_hrp_weights(cov, corr)
    def ivp_fn(cov, corr, **kw): return compute_ivp_weights(cov, corr)
    def cla_fn(cov, corr, **kw): return compute_cla_weights(cov, corr)
    
    def hrp_sent_fn(cov, corr, sentiment_scores=None, current_vol=None, vol_history=None, **kw):
        return compute_sentiment_hrp_weights(
            cov, corr, sentiment_scores=sentiment_scores,
            lam=0.3, panic_threshold=-0.5, panic_factor=0.1,
            use_dynamic_lambda=True, current_vol=current_vol, vol_history=vol_history
        )
    
    backtest_returns, weight_history = run_walk_forward_backtest(
        returns_data=returns,
        portfolio_fns={'HRP': hrp_fn, 'IVP': ivp_fn, 'CLA': cla_fn, 'HRP-Sent': hrp_sent_fn},
        lookback=126, cost_bps=10, rebalance_freq=21,
        sentiment_data={'HRP-Sent': selected_sentiment},
    )
    print('Backtest complete!')

    report = generate_performance_report(backtest_returns, weight_history_dict=weight_history, rebalance_freq=21)
    display(report)
    report.to_csv('output/backtest/performance_report.csv')

    plot_cumulative_returns(backtest_returns, title='Cumulative Returns: HRP vs IVP vs CLA vs HRP-Sent',
                            save_path='output/backtest/cumulative_returns.png')
    
    plot_drawdowns(backtest_returns, title='Drawdowns: HRP vs IVP vs CLA vs HRP-Sent',
                   save_path='output/backtest/drawdowns.png')

    p_val = bootstrap_sharpe_test(backtest_returns['HRP-Sent'], backtest_returns['HRP'], n_boot=10000)
    
    print(f'Bootstrap Sharpe Test (HRP-Sent vs HRP):')
    print(f'  p-value = {p_val:.4f}')
    print(f'  Significant at 5%: {p_val < 0.05}')
    print(f'  Significant at 10%: {p_val < 0.10}')
    
    with open('output/backtest/statistical_tests.txt', 'w') as f:
        f.write(f'Bootstrap Sharpe Ratio Test (HRP-Sent vs HRP)\np-value: {p_val:.4f}\n')

    lambdas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80, 1.0]
    sharpe_results = []
    
    for lam_val in lambdas:
        def make_fn(lv):
            def fn(cov, corr, sentiment_scores=None, **kw):
                return compute_sentiment_hrp_weights(cov, corr, sentiment_scores=sentiment_scores,
                                                     lam=lv, panic_threshold=-0.5, panic_factor=0.1)
            return fn
    
        sweep_ret, _ = run_walk_forward_backtest(
            returns_data=returns,
            portfolio_fns={'HRP-Sent': make_fn(lam_val)},
            lookback=126, cost_bps=10, rebalance_freq=21,
            sentiment_data={'HRP-Sent': selected_sentiment},
        )
        sharpe_results.append({'lambda': lam_val, 'Sharpe': compute_sharpe_ratio(sweep_ret['HRP-Sent'])})
    
    sweep_df = pd.DataFrame(sharpe_results)
    sweep_df.to_csv('output/sensitivity/lambda_sweep.csv', index=False)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sweep_df['lambda'], sweep_df['Sharpe'], 'o-', color='teal', linewidth=2)
    ax.set_xlabel('Lambda (Sentiment Sensitivity)')
    ax.set_ylabel('Annualized Sharpe Ratio')
    ax.set_title('Sensitivity Analysis: Sharpe vs Lambda', fontweight='bold')
    ax.axhline(compute_sharpe_ratio(backtest_returns['HRP']), color='gray', linestyle='--', label='Baseline HRP')
    ax.legend()
    plt.tight_layout()
    plt.savefig('output/sensitivity/lambda_sweep.png', dpi=300)
    plt.show()

    shutil.make_archive('results', 'zip', 'output')
    from google.colab import files
    files.download('results.zip')

