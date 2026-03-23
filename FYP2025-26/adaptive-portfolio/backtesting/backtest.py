"""
Backtesting framework.

Runs a trained PPO agent over a date range and compares against benchmarks.
"""

import os, sys
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import TICKERS, LOOKBACK, INITIAL_CASH, MODEL_DIR
from data.downloader import download_data, align_data
from data.preprocessor import (
    build_feature_matrix, normalize_features,
    make_sequences, train_test_split_idx,
)
from environment.portfolio_env import PortfolioEnv
from models.ppo import PPOAgent
from utils.metrics import (
    compute_metrics, benchmark_equal_weight, benchmark_buy_and_hold,
)


def load_agent(mode: str, n_features: int) -> PPOAgent:
    path   = os.path.join(MODEL_DIR, f"ppo_{mode}.pt")
    agent  = PPOAgent(n_features=n_features, lookback=LOOKBACK, n_assets=len(TICKERS))
    agent.load(path)
    return agent


def run_backtest(
    start_date: str,
    end_date: str,
    initial_cash: float = INITIAL_CASH,
    mode: str = "real",
) -> dict:
    """
    Full backtest pipeline.

    Returns a dict with:
      - dates            : pd.DatetimeIndex
      - ppo_values       : np.ndarray  portfolio value series
      - equal_values     : np.ndarray
      - bah_values       : np.ndarray
      - weights_history  : np.ndarray  (T, n_assets)
      - metrics_ppo      : dict
      - metrics_equal    : dict
      - metrics_bah      : dict
      - tickers          : list
    """
    # ── Data ──────────────────────────────────────────────────────────────────
    raw      = download_data(start=start_date, end=end_date, cache=False)
    combined = align_data(raw)
    X, names, dates = build_feature_matrix(combined)

    # Normalise using full-period scaler (fit on all available data)
    split    = train_test_split_idx(len(X))
    X_norm, _= normalize_features(X, split)

    # Returns aligned to sequences
    closes = pd.DataFrame({t: combined[t]["Close"].reindex(dates) for t in TICKERS}).ffill()
    returns_all = closes.pct_change().fillna(0).values.astype(np.float32)

    seqs = make_sequences(X_norm, LOOKBACK)
    rets = returns_all[LOOKBACK:]
    seq_dates = dates[LOOKBACK:]

    # ── Agent ─────────────────────────────────────────────────────────────────
    n_feat = seqs.shape[2]
    agent  = load_agent(mode, n_feat)

    env    = PortfolioEnv(seqs, rets, initial_cash=initial_cash)
    obs, _ = env.reset()
    done   = False

    ppo_values    = [initial_cash]
    weights_hist  = []

    while not done:
        with torch.no_grad():
            obs_t  = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
            mean, _, _ = agent.network(obs_t)
            action = mean.squeeze(0).cpu().numpy()
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        ppo_values.append(info["portfolio_value"])
        weights_hist.append(info["weights"])

    ppo_values   = np.array(ppo_values)
    weights_hist = np.array(weights_hist)

    # ── Benchmarks ────────────────────────────────────────────────────────────
    equal_values = benchmark_equal_weight(rets, initial_cash)
    bah_values   = benchmark_buy_and_hold(rets, initial_cash)

    # Trim to same length
    T = min(len(ppo_values), len(equal_values), len(bah_values))
    ppo_values   = ppo_values[:T]
    equal_values = equal_values[:T]
    bah_values   = bah_values[:T]

    return {
        "dates"          : seq_dates[:T],
        "ppo_values"     : ppo_values,
        "equal_values"   : equal_values,
        "bah_values"     : bah_values,
        "weights_history": weights_hist,
        "metrics_ppo"    : compute_metrics(ppo_values, weights_hist),
        "metrics_equal"  : compute_metrics(equal_values),
        "metrics_bah"    : compute_metrics(bah_values),
        "tickers"        : TICKERS,
    }


if __name__ == "__main__":
    results = run_backtest("2023-01-01", "2026-02-28", mode="real")
    m = results["metrics_ppo"]
    print(f"PPO  | Sharpe: {m['sharpe']:.3f} | Sortino: {m['sortino']:.3f} | MaxDD: {m['max_drawdown']:.2%} | Return: {m['cum_return']:.2%}")
    m = results["metrics_equal"]
    print(f"EqWt | Sharpe: {m['sharpe']:.3f} | Sortino: {m['sortino']:.3f} | MaxDD: {m['max_drawdown']:.2%} | Return: {m['cum_return']:.2%}")
    m = results["metrics_bah"]
    print(f"B&H  | Sharpe: {m['sharpe']:.3f} | Sortino: {m['sortino']:.3f} | MaxDD: {m['max_drawdown']:.2%} | Return: {m['cum_return']:.2%}")
