"""Adversarial scenario stress tests.

Each scenario transforms either the SPEC (e.g. cost multipliers) or the
PRICE SERIES (e.g. gap shock, regime slice) and re-runs the backtest.
All transformations are deterministic.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from ._common import backtest_metrics, deepcopy_spec


def _scale_costs(spec: dict[str, Any], mult: float) -> dict[str, Any]:
    s = deepcopy_spec(spec)
    s["costs"]["commission_bps"] = float(s["costs"]["commission_bps"]) * mult
    s["costs"]["slippage_bps"]   = float(s["costs"]["slippage_bps"])   * mult
    return s


def _gap_shock(prices: pd.DataFrame, pct: float, bar_fraction: float = 0.5) -> pd.DataFrame:
    """Apply a multiplicative shock (1 + pct) starting at `bar_fraction` of the series."""
    df = prices.copy()
    cut = int(len(df) * bar_fraction)
    cols = ["Open", "High", "Low", "Close", "Adj Close"]
    df.iloc[cut:, df.columns.get_indexer(cols)] *= (1.0 + pct)
    return df


def _first_half(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.iloc[: len(prices) // 2].copy()


def _second_half(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.iloc[len(prices) // 2 :].copy()


def run_adversarial(spec: dict[str, Any], prices: pd.DataFrame) -> dict[str, Any]:
    scenarios: list[dict[str, Any]] = []

    def _record(sid: str, desc: str, s: dict[str, Any], p: pd.DataFrame) -> None:
        try:
            m = backtest_metrics(s, p)
        except Exception as e:
            scenarios.append({
                "id": sid, "description": desc,
                "total_return": float("nan"), "sharpe": float("nan"),
                "max_drawdown": float("nan"), "n_trades": 0,
            })
            return
        scenarios.append({
            "id": sid,
            "description": desc,
            "total_return": m["total_return"],
            "sharpe":       m["sharpe"],
            "max_drawdown": m["max_drawdown"],
            "n_trades":     m["n_trades"],
        })

    _record("baseline",        "Unmodified spec and prices.",                     spec, prices)
    _record("costs_2x",        "Transaction costs doubled.",            _scale_costs(spec, 2.0), prices)
    _record("costs_5x",        "Transaction costs multiplied by 5.",    _scale_costs(spec, 5.0), prices)
    _record("gap_down_10pct",  "Mid-series 10% gap-down on all prices.", spec, _gap_shock(prices, -0.10))
    _record("gap_up_10pct",    "Mid-series 10% gap-up on all prices.",   spec, _gap_shock(prices,  0.10))
    _record("first_half",      "First-half regime only.",                spec, _first_half(prices))
    _record("second_half",     "Second-half regime only.",               spec, _second_half(prices))

    return {"scenarios": scenarios}
