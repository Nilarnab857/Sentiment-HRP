# Sentiment-Conditioned Hierarchical Risk Parity (HRP)

A quantitative portfolio optimization pipeline that extends López de Prado's Hierarchical Risk Parity (2016) with NLP-derived sentiment signals from real financial news.

## Architecture

```
Financial News (Finnhub API)
        │
        ▼
┌───────────────────┐     ┌──────────────────────┐
│   NLP Layer       │     │   Portfolio Layer     │
│                   │     │                       │
│ • FinBERT         │────▶│ • HRP (baseline)      │
│ • FinBERT-tone    │     │ • IVP                 │
│ • Twitter-RoBERTa │     │ • CLA (Min-Variance)  │
│                   │     │ • HRP-Sent (ours)     │
└───────────────────┘     └──────────┬────────────┘
                                     │
                                     ▼
                          ┌──────────────────────┐
                          │  Walk-Forward Backtest│
                          │  + Transaction Costs  │
                          │  + Statistical Tests  │
                          └──────────────────────┘
```

## Key Features

- **Multi-model NLP evaluation**: Systematic comparison of 3 sentiment models (FinBERT, FinBERT-tone, Twitter-RoBERTa) on real financial news headlines
- **Real news data**: Uses Finnhub API for ticker-mapped historical news (no synthetic proxies)
- **Sentiment-Conditioned HRP**: Multiplicative tilt with panic threshold and regime-aware dynamic λ
- **Walk-forward backtest**: Rolling-window covariance estimation with 10 bps transaction costs
- **Statistical rigor**: Bootstrap Sharpe ratio tests (Ledoit & Wolf, 2008) and sensitivity analysis

## Project Structure

```
HRP/
├── src/                          # Reusable Python package
│   ├── data/                     # Market data & synthetic generators
│   ├── portfolio/                # HRP, IVP, CLA, Sentiment-HRP
│   ├── nlp/                      # Multi-model sentiment, news fetchers
│   ├── backtest/                 # Walk-forward engine, metrics, stat tests
│   └── visualization/            # Plotting functions
├── notebooks/                    # Executable analysis notebooks
│   ├── 01_dataset_eda.ipynb      # News API coverage comparison
│   ├── 02_model_finbert.ipynb    # FinBERT evaluation
│   ├── 03_model_finbert_tone.ipynb  # FinBERT-tone evaluation
│   ├── 04_model_twitter_roberta.ipynb # Twitter-RoBERTa evaluation
│   └── 05_final_backtest.ipynb   # Model comparison & portfolio backtest
├── data/                         # Cached data (auto-generated)
│   ├── news/                     # Cached Finnhub news CSVs
│   └── prices/                   # Cached market price CSVs
├── output/                       # All results (auto-generated)
│   ├── data_eda/                 # Dataset EDA plots
│   ├── models/{model_name}/      # Per-model scored news & distributions
│   ├── backtest/                 # Performance reports, equity curves
│   └── sensitivity/              # Lambda sweep results
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# 1. Clone & install
git clone https://github.com/yourusername/HRP.git
cd HRP
pip install -r requirements.txt

# 2. Set API keys
cp .env.example .env
# Edit .env with your Finnhub and Alpha Vantage keys

# 3. Run notebooks in order
# 01 → EDA, 02-04 → Model scoring, 05 → Final backtest
```

## Universe

20 assets covering Tech, Financials, Industrials, Healthcare, Consumer, Energy, and Macro ETFs:

| Sector | Tickers |
|--------|---------|
| Technology | AAPL, MSFT, NVDA, AMZN, GOOGL |
| Financials & Industrials | JPM, BAC, CAT, BA |
| Healthcare & Consumer | JNJ, PFE, PG, KO |
| Energy | XOM, CVX |
| Macro ETFs | SPY, QQQ, TLT, GLD, VNQ |

## References

- López de Prado, M. (2016). *Building Diversified Portfolios that Outperform Out-of-Sample*. SSRN #2708678
- Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-Trained Language Models*. arXiv:1908.10063
- Huang, A. H., et al. (2020). *FinBERT: A Large Language Model for Extracting Information from Financial Text*. Contemporary Accounting Research
- Loureiro, D., et al. (2022). *TimeLMs: Diachronic Language Models from Twitter*. ACL 2022
- Ledoit, O. & Wolf, M. (2008). *Robust Performance Hypothesis Testing with the Sharpe Ratio*. Journal of Empirical Finance
