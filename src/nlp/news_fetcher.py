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

import os
import time
from datetime import datetime, timedelta

import pandas as pd
import feedparser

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
