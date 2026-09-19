"""
Visualization functions for portfolio and sentiment analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Set styling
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
