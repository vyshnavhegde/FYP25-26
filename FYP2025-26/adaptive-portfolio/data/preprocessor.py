"""
Feature engineering: technical indicators, returns, normalization.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
import ta
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import TICKERS, LOOKBACK, TRAIN_SPLIT


# ── per-asset features ────────────────────────────────────────────────────────

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a single-asset OHLCV DataFrame, return a feature DataFrame.
    Features: OHLCV, returns, log-returns, RSI, MACD, BB, ATR, SMA, EMA, volatility.
    """
    out = pd.DataFrame(index=df.index)

    close = df["Close"].squeeze()
    high  = df["High"].squeeze()
    low   = df["Low"].squeeze()
    vol   = df["Volume"].squeeze()

    # Price & volume
    out["close"]  = close
    out["high"]   = high
    out["low"]    = low
    out["volume"] = vol

    # Returns
    out["return_1d"]     = close.pct_change()
    out["log_return_1d"] = np.log(close / close.shift(1))
    out["return_5d"]     = close.pct_change(5)
    out["return_20d"]    = close.pct_change(20)

    # Volatility (rolling std of log returns)
    out["volatility_10"] = out["log_return_1d"].rolling(10).std()
    out["volatility_20"] = out["log_return_1d"].rolling(20).std()

    # Moving averages
    out["sma_10"]  = ta.trend.sma_indicator(close, window=10)
    out["sma_20"]  = ta.trend.sma_indicator(close, window=20)
    out["sma_50"]  = ta.trend.sma_indicator(close, window=50)
    out["ema_12"]  = ta.trend.ema_indicator(close, window=12)
    out["ema_26"]  = ta.trend.ema_indicator(close, window=26)

    # Price relative to MAs (normalised)
    out["price_sma20_ratio"] = close / out["sma_20"]
    out["price_sma50_ratio"] = close / out["sma_50"]

    # RSI
    out["rsi_14"] = ta.momentum.rsi(close, window=14)

    # MACD
    macd = ta.trend.MACD(close)
    out["macd"]        = macd.macd()
    out["macd_signal"] = macd.macd_signal()
    out["macd_diff"]   = macd.macd_diff()

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(close, window=20)
    out["bb_upper"]  = bb.bollinger_hband()
    out["bb_lower"]  = bb.bollinger_lband()
    out["bb_pband"]  = bb.bollinger_pband()   # % position within bands
    out["bb_wband"]  = bb.bollinger_wband()   # band width

    # ATR
    out["atr_14"] = ta.volatility.average_true_range(high, low, close, window=14)

    return out.replace([np.inf, -np.inf], np.nan)


# ── multi-asset pipeline ──────────────────────────────────────────────────────

def build_feature_matrix(
    combined: pd.DataFrame,
    tickers: list = TICKERS,
) -> tuple[np.ndarray, list, pd.DatetimeIndex]:
    """
    Build (T, N_assets * n_features) feature matrix.
    Returns (array, feature_names, dates).
    """
    asset_frames = []
    feature_names = []

    for ticker in tickers:
        df_ticker = combined[ticker]
        feats = compute_features(df_ticker)
        feats.columns = [f"{ticker}_{c}" for c in feats.columns]
        asset_frames.append(feats)
        feature_names.extend(feats.columns.tolist())

    full = pd.concat(asset_frames, axis=1)
    full = full.dropna()

    return full.values.astype(np.float32), feature_names, full.index


def normalize_features(
    X: np.ndarray,
    train_end_idx: int,
) -> tuple[np.ndarray, RobustScaler]:
    """
    Fit RobustScaler on train portion, transform all data.
    """
    scaler = RobustScaler()
    scaler.fit(X[:train_end_idx])
    return scaler.transform(X), scaler


def make_sequences(
    X: np.ndarray,
    lookback: int = LOOKBACK,
) -> np.ndarray:
    """
    Convert (T, F) array to (T-lookback, lookback, F) sequences.
    """
    seqs = []
    for i in range(lookback, len(X)):
        seqs.append(X[i - lookback : i])
    return np.array(seqs, dtype=np.float32)


def train_test_split_idx(n: int, split: float = TRAIN_SPLIT) -> int:
    return int(n * split)


if __name__ == "__main__":
    from downloader import download_data, align_data
    raw = download_data()
    combined = align_data(raw)
    X, names, dates = build_feature_matrix(combined)
    split = train_test_split_idx(len(X))
    X_norm, scaler = normalize_features(X, split)
    seqs = make_sequences(X_norm)
    print(f"Feature matrix: {X.shape}, Sequences: {seqs.shape}")
