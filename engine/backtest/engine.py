"""Stateful backtest loop. See `engine.backtest.execution` for the model."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .rules import combine, rule_signal


def run_backtest(spec: dict[str, Any], prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Run the deterministic backtest.

    Returns {"signals": DataFrame, "positions": DataFrame,
             "equity": DataFrame,  "trades":    DataFrame}.
    """
    if prices.empty:
        raise ValueError("prices is empty")

    close = prices["Close"].astype(float)
    open_ = prices["Open"].astype(float)

    indicator_entry_rules = [
        r for r in spec["entry_rules"]
        if r["type"] not in ("stop_loss", "take_profit", "trailing_stop", "time_exit")
    ]
    if not indicator_entry_rules:
        raise ValueError("entry_rules contain no indicator-based rules")
    entry_sig = combine(
        [rule_signal(r, close) for r in indicator_entry_rules], spec["entry_logic"]
    )

    indicator_exit_rules = [
        r for r in spec["exit_rules"]
        if r["type"] not in ("stop_loss", "take_profit", "trailing_stop", "time_exit")
    ]
    path_exit_rules = [
        r for r in spec["exit_rules"]
        if r["type"] in ("stop_loss", "take_profit", "trailing_stop", "time_exit")
    ]

    if indicator_exit_rules:
        indicator_exit_sig = combine(
            [rule_signal(r, close) for r in indicator_exit_rules],
            spec["exit_logic"] if len(indicator_exit_rules) > 1 else "any",
        )
    else:
        indicator_exit_sig = pd.Series(False, index=close.index)

    signals_df = pd.DataFrame({
        "entry_signal": entry_sig.astype(bool),
        "exit_signal":  indicator_exit_sig.astype(bool),
    })

    # -- stateful simulation --
    n = len(prices)
    cash = float(spec["initial_capital"])
    shares = 0.0
    entry_price: float | None = None
    entry_bar: int | None = None
    peak_since_entry: float | None = None

    cost_bps = float(spec["costs"]["commission_bps"] + spec["costs"]["slippage_bps"])
    cost_rate = cost_bps * 1e-4
    sizing_frac = float(spec["position_sizing"]["value"])

    stop_loss_pct     = next((r["pct"]  for r in path_exit_rules if r["type"] == "stop_loss"),     None)
    take_profit_pct   = next((r["pct"]  for r in path_exit_rules if r["type"] == "take_profit"),   None)
    trailing_stop_pct = next((r["pct"]  for r in path_exit_rules if r["type"] == "trailing_stop"), None)
    time_exit_bars    = next((r["bars"] for r in path_exit_rules if r["type"] == "time_exit"),     None)

    positions = np.zeros(n, dtype=np.int8)
    equity = np.zeros(n, dtype=np.float64)
    trades: list[dict[str, Any]] = []

    closes = close.to_numpy()
    opens = open_.to_numpy()
    entry_arr = signals_df["entry_signal"].to_numpy()
    exit_arr = signals_df["exit_signal"].to_numpy()
    dates = prices.index

    for i in range(n):
        c = closes[i]
        # Mark-to-market at end of bar i, BEFORE any execution at open_{i+1}.
        equity[i] = cash + shares * c
        positions[i] = 1 if shares > 0 else 0

        if shares > 0 and peak_since_entry is not None and c > peak_since_entry:
            peak_since_entry = c

        want_exit = False
        exit_reason: str | None = None

        if shares > 0 and entry_price is not None:
            if stop_loss_pct is not None and c <= entry_price * (1.0 - stop_loss_pct):
                want_exit, exit_reason = True, "stop_loss"
            elif take_profit_pct is not None and c >= entry_price * (1.0 + take_profit_pct):
                want_exit, exit_reason = True, "take_profit"
            elif trailing_stop_pct is not None and peak_since_entry is not None \
                    and c <= peak_since_entry * (1.0 - trailing_stop_pct):
                want_exit, exit_reason = True, "trailing_stop"
            elif time_exit_bars is not None and entry_bar is not None \
                    and (i - entry_bar) >= time_exit_bars:
                want_exit, exit_reason = True, "time_exit"
            elif bool(exit_arr[i]):
                want_exit, exit_reason = True, "indicator_exit"

        want_entry = shares == 0 and bool(entry_arr[i])

        if i + 1 < n:
            next_open = opens[i + 1]
            if want_exit and shares > 0:
                proceeds = shares * next_open
                cost = proceeds * cost_rate
                cash += proceeds - cost
                trades.append({
                    "entry_date": dates[entry_bar].strftime("%Y-%m-%d") if entry_bar is not None else "",
                    "exit_date":  dates[i + 1].strftime("%Y-%m-%d"),
                    "entry_price": float(entry_price) if entry_price is not None else float("nan"),
                    "exit_price":  float(next_open),
                    "shares":      float(shares),
                    "pnl": float(proceeds - cost - (shares * entry_price) * (1.0 + cost_rate)) if entry_price else 0.0,
                    "return_pct": float((next_open / entry_price) - 1.0) if entry_price else float("nan"),
                    "exit_reason": exit_reason or "",
                    "bars_held":   int((i + 1) - (entry_bar if entry_bar is not None else i + 1)),
                })
                shares = 0.0
                entry_price = None
                entry_bar = None
                peak_since_entry = None

            if want_entry and shares == 0:
                alloc = cash * sizing_frac
                gross_shares = alloc / (next_open * (1.0 + cost_rate))
                shares = gross_shares
                fill_notional = shares * next_open
                cost = fill_notional * cost_rate
                cash -= fill_notional + cost
                entry_price = float(next_open)
                entry_bar = i + 1
                peak_since_entry = float(next_open)

    equity_series = pd.Series(equity, index=prices.index, name="equity")
    positions_series = pd.Series(positions, index=prices.index, name="position")

    trades_df = pd.DataFrame(trades, columns=[
        "entry_date", "exit_date", "entry_price", "exit_price",
        "shares", "pnl", "return_pct", "exit_reason", "bars_held",
    ])

    signals_out = signals_df.copy()
    signals_out["close"] = closes

    return {
        "signals":   signals_out,
        "positions": positions_series.to_frame(),
        "equity":    equity_series.to_frame(),
        "trades":    trades_df,
    }
