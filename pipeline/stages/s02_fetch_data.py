"""Stage 2 — DATA_FETCHED_OR_SIMULATED.

For each strategy we fetch (or read from cache) daily prices. This stage
runs BEFORE formalisation so we can commit to a default date range upfront.
The per-strategy spec in stage 3 may narrow the window; stage 5 then slices
the cached prices accordingly.

No LLM. No RNG. Uses the yfinance cache.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from engine.data import load_prices
from engine.io import read_json, sha256_file, write_json
from engine.validation import validate

from ..config import PipelineConfig
from ..paths import Paths

# Default universe: inferred per-strategy by a tiny keyword scan.
# This is a pre-formalisation heuristic; the real universe is fixed in
# Stage 3 via the LLM/heuristic spec. We still persist a reasonable first
# guess so the data fetch is non-destructive.
DEFAULT_START = "2015-01-01"
DEFAULT_END = "2024-12-31"

# Common tickers that tend to appear in retail strategy text. Order matters
# (prefer exact token matches); falls back to SPY.
_TICKER_HINTS = ["SPY", "QQQ", "IWM", "DIA", "AAPL", "MSFT", "AMZN", "GOOGL",
                 "META", "TSLA", "NVDA", "BTC-USD", "ETH-USD"]


def _guess_ticker(text: str) -> str:
    upper = text.upper()
    for t in _TICKER_HINTS:
        if f" {t} " in f" {upper} " or f" {t}." in upper or f"{t}:" in upper:
            return t
    return "SPY"


def run(paths: Paths, cfg: PipelineConfig) -> dict[str, Any]:
    strategies = read_json(paths.strategies_json)["strategies"]
    datasets: list[dict[str, Any]] = []
    universe: set[str] = set()

    for entry in strategies:
        sid = entry["id"]
        ticker = _guess_ticker(entry["text"])
        universe.add(ticker)
        ld = paths.ledger_dir(sid)
        ld.mkdir(parents=True, exist_ok=True)

        prices = load_prices(ticker, DEFAULT_START, DEFAULT_END)
        prices_path = ld / "prices.csv"
        prices.to_csv(prices_path, float_format="%.6f")
        prices_hash = sha256_file(prices_path)

        # Benchmark (SPY by default). Skip if same as primary.
        benchmark = "SPY" if ticker != "SPY" else None
        benchmark_hash: str | None = None
        if benchmark:
            bm = load_prices(benchmark, DEFAULT_START, DEFAULT_END)
            bpath = ld / "benchmark.csv"
            bm.to_csv(bpath, float_format="%.6f")
            benchmark_hash = sha256_file(bpath)
            universe.add(benchmark)

        datasets.append({
            "strategy_id": sid,
            "ticker": ticker,
            "start_date": DEFAULT_START,
            "end_date": DEFAULT_END,
            "n_bars": int(prices.shape[0]),
            "first_date": prices.index[0].strftime("%Y-%m-%d"),
            "last_date": prices.index[-1].strftime("%Y-%m-%d"),
            "prices_sha256": prices_hash,
            "benchmark": benchmark,
            "benchmark_sha256": benchmark_hash,
        })

    manifest = {
        "schema_version": "1.0.0",
        "source": "yfinance",
        "universe": sorted(universe),
        "datasets": datasets,
    }
    validate(manifest, "data_manifest")
    write_json(paths.data_manifest, manifest)
    return manifest
