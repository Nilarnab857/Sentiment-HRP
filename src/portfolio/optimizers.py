"""
Portfolio optimization engines.

Implements:
- HRP  (Hierarchical Risk Parity) — López de Prado (2016)
- IVP  (Inverse-Variance Portfolio)
- CLA  (Minimum-Variance via SLSQP)

Reference: López de Prado, M. (2016). Building Diversified Portfolios
           that Outperform Out-of-Sample. SSRN #2708678
"""

import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from scipy.optimize import minimize
from scipy.spatial.distance import squareform


# ═══════════════════════════════════════════════════════════════════════
#  HRP: Hierarchical Risk Parity
# ═══════════════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════════════
#  IVP: Inverse-Variance Portfolio
# ═══════════════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════════════
#  CLA: Minimum-Variance Portfolio (SLSQP)
# ═══════════════════════════════════════════════════════════════════════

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
