"""Price-data loader. yfinance first; re-read from disk for canonical form.

No RNG. Deterministic CSV format (fixed float precision, sorted index).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .cache import CACHE_DIR, cache_path


def _fetch_yfinance(ticker: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf  # lazy import

    df = yf.download(
        ticker, start=start, end=end,
        progress=False, auto_adjust=False, actions=False, threads=False,
    )
    if df is None or df.empty:
        raise RuntimeError(f"yfinance returned empty data for {ticker} {start}..{end}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"yfinance missing columns {missing} for {ticker}")
    df = df[cols].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    return df


def load_prices(ticker: str, start: str, end: str, *, force_refresh: bool = False) -> pd.DataFrame:
    """Load prices for ticker in [start, end). Uses CSV cache keyed by tuple."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cpath = cache_path(ticker, start, end)
    if force_refresh or not cpath.exists():
        df = _fetch_yfinance(ticker, start, end).sort_index()
        df.to_csv(cpath, float_format="%.6f")
    # Re-read canonical representation so downstream hashing is stable.
    df = pd.read_csv(cpath, parse_dates=["Date"], index_col="Date").sort_index()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    return df
