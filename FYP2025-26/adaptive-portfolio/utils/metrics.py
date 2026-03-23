"""
Performance metrics: Sharpe, Sortino, max drawdown, cumulative return.
"""

import numpy as np


def sharpe_ratio(returns: np.ndarray, risk_free: float = 0.0, periods: int = 252) -> float:
    """Annualised Sharpe ratio."""
    excess = returns - risk_free / periods
    if excess.std() < 1e-9:
        return 0.0
    return float(np.sqrt(periods) * excess.mean() / excess.std())


def sortino_ratio(returns: np.ndarray, risk_free: float = 0.0, periods: int = 252) -> float:
    """Annualised Sortino ratio (penalises downside deviation only)."""
    excess   = returns - risk_free / periods
    downside = excess[excess < 0]
    if len(downside) < 2 or downside.std() < 1e-9:
        return 0.0
    return float(np.sqrt(periods) * excess.mean() / downside.std())


def max_drawdown(portfolio_values: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown."""
    peak = np.maximum.accumulate(portfolio_values)
    dd   = (peak - portfolio_values) / (peak + 1e-9)
    return float(dd.max())


def cumulative_return(portfolio_values: np.ndarray) -> float:
    return float((portfolio_values[-1] / portfolio_values[0]) - 1.0)


def compute_metrics(portfolio_values: np.ndarray, weights_hist: np.ndarray = None) -> dict:
    """
    Compute all key metrics from a portfolio value series.

    Parameters
    ----------
    portfolio_values : (T,) array of portfolio values
    weights_hist     : (T, n_assets) optional weight history

    Returns
    -------
    dict with sharpe, sortino, max_drawdown, cum_return, and optionally avg_turnover
    """
    rets = np.diff(portfolio_values) / (portfolio_values[:-1] + 1e-9)

    metrics = {
        "sharpe"      : sharpe_ratio(rets),
        "sortino"     : sortino_ratio(rets),
        "max_drawdown": max_drawdown(portfolio_values),
        "cum_return"  : cumulative_return(portfolio_values),
        "daily_returns": rets,
        "portfolio_values": portfolio_values,
    }

    if weights_hist is not None and len(weights_hist) > 1:
        turnover = np.abs(np.diff(weights_hist, axis=0)).sum(axis=1).mean()
        metrics["avg_turnover"] = float(turnover)

    return metrics


def benchmark_equal_weight(returns_matrix: np.ndarray, initial_cash: float = 10_000.0) -> np.ndarray:
    """
    Equal-weight buy-and-rebalance portfolio.
    returns_matrix: (T, n_assets) daily returns
    """
    n_assets = returns_matrix.shape[1]
    weights  = np.ones(n_assets) / n_assets
    port_ret = returns_matrix @ weights
    values   = initial_cash * np.cumprod(1 + port_ret)
    return np.concatenate([[initial_cash], values])


def benchmark_buy_and_hold(returns_matrix: np.ndarray, initial_cash: float = 10_000.0) -> np.ndarray:
    """
    Buy-and-hold equal allocation (weights drift with prices).
    """
    n_assets = returns_matrix.shape[1]
    alloc    = initial_cash / n_assets
    asset_values = alloc * np.cumprod(1 + returns_matrix, axis=0)
    port_values  = asset_values.sum(axis=1)
    return np.concatenate([[initial_cash], port_values])
