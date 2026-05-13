"""Stage 5 — BACKTESTS_EXECUTED.

For each strategy, run the deterministic backtest engine and stash the
result in memory. Stage 6 writes the ledger to CSVs.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from engine.backtest import run_backtest
from engine.data import load_prices
from engine.io import read_json

from ..paths import Paths


def _slice_by_spec(prices: pd.DataFrame, spec: dict[str, Any]) -> pd.DataFrame:
    start = pd.Timestamp(spec["start_date"])
    end = pd.Timestamp(spec["end_date"])
    return prices.loc[(prices.index >= start) & (prices.index <= end)]


def run(paths: Paths) -> dict[str, Any]:
    strategies = read_json(paths.strategies_json)["strategies"]
    results: dict[str, dict[str, Any]] = {}
    for entry in strategies:
        sid = entry["id"]
        spec = read_json(paths.spec(sid))
        prices_path = paths.ledger_dir(sid) / "prices.csv"
        prices = pd.read_csv(prices_path, parse_dates=["Date"], index_col="Date")
        sliced = _slice_by_spec(prices, spec)
        if sliced.empty:
            # Spec-narrowed range has no data in the fetched window: refetch.
            sliced = load_prices(spec["universe"][0], spec["start_date"], spec["end_date"])
            sliced.to_csv(prices_path, float_format="%.6f")
            sliced = pd.read_csv(prices_path, parse_dates=["Date"], index_col="Date")
        out = run_backtest(spec, sliced)
        results[sid] = {"prices_used": sliced, **out}
    # Return handles by reference for Stage 6 to write.
    return {"n_backtested": len(results), "results": results}
