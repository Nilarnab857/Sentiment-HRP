"""
Sentiment-Conditioned HRP.

Extends baseline HRP with a sentiment-based multiplicative tilt,
panic threshold mechanism, and optional regime-aware dynamic lambda.
"""

import numpy as np
import pandas as pd

from src.portfolio.optimizers import compute_hrp_weights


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
