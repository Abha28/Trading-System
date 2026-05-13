"""Stage 2: deterministic price data loader.

Uses yfinance. Results are cached locally on first fetch so subsequent runs
are offline and bit-identical. The cache key is (ticker, start, end).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .io_utils import sha256_file, write_json


CACHE_DIR = Path("data_cache")


def _cache_path(ticker: str, start: str, end: str) -> Path:
    safe = ticker.replace("/", "_").replace("\\", "_")
    return CACHE_DIR / f"{safe}__{start}__{end}.csv"


def _fetch_yfinance(ticker: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf  # lazy import

    df = yf.download(
        ticker,
        start=start,
        end=end,
        progress=False,
        auto_adjust=False,
        actions=False,
        threads=False,
    )
    if df is None or df.empty:
        raise RuntimeError(f"yfinance returned empty data for {ticker} {start}..{end}")
    # yfinance may return MultiIndex columns when multiple tickers; flatten defensively.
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
    """Load prices for ticker between [start, end). Uses CSV cache on disk."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cpath = _cache_path(ticker, start, end)
    if not force_refresh and cpath.exists():
        df = pd.read_csv(cpath, parse_dates=["Date"], index_col="Date")
    else:
        df = _fetch_yfinance(ticker, start, end)
        # Deterministic write (sorted index, fixed float format).
        df = df.sort_index()
        df.to_csv(cpath, float_format="%.6f")
    # Re-read from disk for canonical representation so hashing is stable
    df = pd.read_csv(cpath, parse_dates=["Date"], index_col="Date").sort_index()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    return df


def stage_data(spec: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Run Stage 2 for the spec's universe (currently single-asset). Writes
    prices.csv and data_manifest.json. Also fetches benchmark if provided.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ticker = spec["universe"][0]
    start = spec["start_date"]
    end = spec["end_date"]

    df = load_prices(ticker, start, end)
    if df.empty:
        raise RuntimeError(f"No price data after loading {ticker} {start}..{end}")

    prices_path = out_dir / "prices.csv"
    df.to_csv(prices_path, float_format="%.6f")
    prices_hash = sha256_file(prices_path)

    benchmark = spec.get("benchmark")
    benchmark_hash = None
    if benchmark:
        bdf = load_prices(benchmark, start, end)
        bpath = out_dir / "benchmark.csv"
        bdf.to_csv(bpath, float_format="%.6f")
        benchmark_hash = sha256_file(bpath)

    manifest = {
        "stage": "data",
        "stage_version": 1,
        "ticker": ticker,
        "start_date": start,
        "end_date": end,
        "n_bars": int(df.shape[0]),
        "first_date": df.index[0].strftime("%Y-%m-%d"),
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "prices_sha256": prices_hash,
        "benchmark": benchmark,
        "benchmark_sha256": benchmark_hash,
        "source": "yfinance",
    }
    write_json(out_dir / "stage2_manifest.json", manifest)
    return manifest
