"""
Download and cache OHLCV data from Yahoo Finance.
"""

import os
import pandas as pd
import yfinance as yf
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import TICKERS, DATA_START, DATA_END, DATA_DIR


def download_data(
    tickers: list = TICKERS,
    start: str = DATA_START,
    end: str = DATA_END,
    cache: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Download OHLCV data for each ticker.
    Returns a dict {ticker: DataFrame}.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    data = {}

    for ticker in tickers:
        cache_path = os.path.join(DATA_DIR, f"{ticker.replace('-','_')}_{start}_{end}.csv")

        if cache and os.path.exists(cache_path):
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            # yfinance sometimes writes a multi-level header; flatten it
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            # Drop any rows where Close is not numeric (stale header rows)
            df = df[pd.to_numeric(df["Close"], errors="coerce").notna()]
            df = df.astype(float)
            print(f"[cache] Loaded {ticker}")
        else:
            print(f"[download] Fetching {ticker} ...")
            df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
            if df.empty:
                print(f"  WARNING: No data for {ticker}")
                continue
            # Flatten MultiIndex columns before saving (newer yfinance versions)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.to_csv(cache_path)

        data[ticker] = df

    return data


def align_data(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Align all tickers to a common date index (inner join on trading days).
    Returns a MultiIndex DataFrame: columns = (field, ticker).
    """
    closes = {t: df["Close"] for t, df in data.items()}
    aligned = pd.DataFrame(closes).dropna()

    # Build full MultiIndex frame aligned to common dates
    frames = {}
    for ticker, df in data.items():
        frames[ticker] = df.reindex(aligned.index).ffill()

    combined = pd.concat(frames, axis=1)  # (date, (ticker, field))
    combined.columns.names = ["Ticker", "Field"]
    return combined


if __name__ == "__main__":
    raw = download_data()
    combined = align_data(raw)
    print(combined.shape)
    print(combined.head())
