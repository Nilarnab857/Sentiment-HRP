"""
Sentiment aggregation and processing.

Takes raw text or pre-fetched news DataFrames, scores them
using a selected model, and aggregates them into daily ticker sentiment.
"""

import numpy as np
import pandas as pd
from src.nlp.models import SentimentModel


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
