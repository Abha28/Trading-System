"""Stage 3: deterministic single-asset long-only backtest engine.

Execution model (documented explicit assumption):
- Signals are evaluated on the close of bar t.
- If a new entry fires at close_t, the trade is opened at open_{t+1}.
- If an exit fires at close_t (including stop/trailing/take-profit which
  reference intrabar events described below), the position is closed at
  open_{t+1}.
- Stop loss, take profit, and trailing stop are evaluated against the
  *close* of the current bar (conservative; no intrabar assumption). If the
  user wants intrabar logic, they must make it explicit.
- Costs: commission_bps + slippage_bps applied on each fill, deducted from
  equity. Total round-trip cost = 2*(commission+slippage) bps on notional.
- Position sizing: fixed_fraction of current equity allocated at entry;
  number of shares fixed until exit.

No randomness anywhere. Output is deterministic given identical inputs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .indicators import ema, rolling_high, rolling_low, rsi_wilder, sma
from .io_utils import sha256_file, write_json


# ---------- rule evaluation ----------

def _rule_signal(rule: dict[str, Any], close: pd.Series) -> pd.Series:
    """Return a boolean series indicating when the rule's condition is True.

    For path-dependent exit rules (stop_loss, take_profit, trailing_stop,
    time_exit) this function returns NaN/False — they are handled inside the
    main loop because they depend on trade state.
    """
    t = rule["type"]
    idx = close.index
    if t == "sma_crossover":
        fast = sma(close, rule["fast"])
        slow = sma(close, rule["slow"])
        if rule["direction"] == "above":
            return (fast > slow).fillna(False)
        return (fast < slow).fillna(False)
    if t == "ema_crossover":
        fast = ema(close, rule["fast"])
        slow = ema(close, rule["slow"])
        if rule["direction"] == "above":
            return (fast > slow).fillna(False)
        return (fast < slow).fillna(False)
    if t == "rsi_threshold":
        r = rsi_wilder(close, rule["period"])
        if rule["direction"] == "below":
            return (r < rule["threshold"]).fillna(False)
        return (r > rule["threshold"]).fillna(False)
    if t == "price_breakout":
        if rule["direction"] == "above":
            hh = rolling_high(close, rule["lookback"])
            return (close > hh).fillna(False)
        ll = rolling_low(close, rule["lookback"])
        return (close < ll).fillna(False)
    if t in ("stop_loss", "take_profit", "trailing_stop", "time_exit"):
        # Path-dependent: handled in main loop. Return all-False placeholder.
        return pd.Series(False, index=idx)
    raise ValueError(f"Unknown rule type: {t}")


def _combine(signals: list[pd.Series], logic: str) -> pd.Series:
    if not signals:
        raise ValueError("No signals to combine")
    if logic == "all":
        out = signals[0].copy()
        for s in signals[1:]:
            out = out & s
        return out
    if logic == "any":
        out = signals[0].copy()
        for s in signals[1:]:
            out = out | s
        return out
    raise ValueError(f"Unknown logic: {logic}")


# ---------- main backtest ----------

def run_backtest(spec: dict[str, Any], prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Run the deterministic backtest. Returns a dict of DataFrames:
        signals, positions, equity, trades.
    """
    if prices.empty:
        raise ValueError("prices is empty")

    close = prices["Close"].astype(float)
    open_ = prices["Open"].astype(float)

    # --- indicator-based entry/exit triggers ---
    rule_triggers_entry = [
        _rule_signal(r, close) for r in spec["entry_rules"]
        if r["type"] not in ("stop_loss", "take_profit", "trailing_stop", "time_exit")
    ]
    if not rule_triggers_entry:
        raise ValueError("entry_rules contain no indicator-based rules")
    entry_sig = _combine(rule_triggers_entry, spec["entry_logic"])

    indicator_exit_rules = [
        r for r in spec["exit_rules"]
        if r["type"] not in ("stop_loss", "take_profit", "trailing_stop", "time_exit")
    ]
    path_exit_rules = [
        r for r in spec["exit_rules"]
        if r["type"] in ("stop_loss", "take_profit", "trailing_stop", "time_exit")
    ]

    if indicator_exit_rules:
        indicator_exit_sig = _combine(
            [_rule_signal(r, close) for r in indicator_exit_rules],
            spec["exit_logic"] if len(indicator_exit_rules) > 1 else "any",
        )
    else:
        indicator_exit_sig = pd.Series(False, index=close.index)

    signals_df = pd.DataFrame(
        {"entry_signal": entry_sig.astype(bool), "exit_signal": indicator_exit_sig.astype(bool)}
    )

    # --- stateful simulation ---
    n = len(prices)
    cash = float(spec["initial_capital"])
    shares = 0.0
    entry_price = None
    entry_bar = None
    peak_since_entry = None

    cost_bps = float(spec["costs"]["commission_bps"] + spec["costs"]["slippage_bps"])
    cost_rate = cost_bps * 1e-4  # fraction per fill
    sizing_frac = float(spec["position_sizing"]["value"])

    # Collect path-exit params
    stop_loss_pct = next((r["pct"] for r in path_exit_rules if r["type"] == "stop_loss"), None)
    take_profit_pct = next((r["pct"] for r in path_exit_rules if r["type"] == "take_profit"), None)
    trailing_stop_pct = next((r["pct"] for r in path_exit_rules if r["type"] == "trailing_stop"), None)
    time_exit_bars = next((r["bars"] for r in path_exit_rules if r["type"] == "time_exit"), None)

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
        # Mark-to-market at current close (state reflects end of bar i BEFORE
        # any execution at open_{i+1}). Position label also reflects this.
        pos_val = shares * c
        mtm = cash + pos_val
        equity[i] = mtm
        positions[i] = 1 if shares > 0 else 0

        # If in position, update peak for trailing stop
        if shares > 0 and peak_since_entry is not None:
            if c > peak_since_entry:
                peak_since_entry = c

        # Determine if we want to act at the *next bar's* open.
        # Decisions are made using information up to close of bar i.
        want_exit = False
        exit_reason = None

        if shares > 0 and entry_price is not None:
            # Path-dependent exits (evaluated on close of bar i)
            if stop_loss_pct is not None and c <= entry_price * (1.0 - stop_loss_pct):
                want_exit = True
                exit_reason = "stop_loss"
            elif take_profit_pct is not None and c >= entry_price * (1.0 + take_profit_pct):
                want_exit = True
                exit_reason = "take_profit"
            elif trailing_stop_pct is not None and peak_since_entry is not None and \
                    c <= peak_since_entry * (1.0 - trailing_stop_pct):
                want_exit = True
                exit_reason = "trailing_stop"
            elif time_exit_bars is not None and entry_bar is not None and \
                    (i - entry_bar) >= time_exit_bars:
                want_exit = True
                exit_reason = "time_exit"
            elif bool(exit_arr[i]):
                want_exit = True
                exit_reason = "indicator_exit"

        want_entry = False
        if shares == 0 and bool(entry_arr[i]):
            want_entry = True

        # Execute at next bar's open (i+1)
        if i + 1 < n:
            next_open = opens[i + 1]
            if want_exit and shares > 0:
                proceeds = shares * next_open
                cost = proceeds * cost_rate
                cash += proceeds - cost
                trades.append({
                    "entry_date": dates[entry_bar].strftime("%Y-%m-%d") if entry_bar is not None else "",
                    "exit_date": dates[i + 1].strftime("%Y-%m-%d"),
                    "entry_price": float(entry_price) if entry_price is not None else float("nan"),
                    "exit_price": float(next_open),
                    "shares": float(shares),
                    "pnl": float(proceeds - cost - (shares * entry_price) * (1.0 + cost_rate)),
                    "return_pct": float((next_open / entry_price) - 1.0) if entry_price else float("nan"),
                    "exit_reason": exit_reason or "",
                    "bars_held": int((i + 1) - (entry_bar if entry_bar is not None else i + 1)),
                })
                shares = 0.0
                entry_price = None
                entry_bar = None
                peak_since_entry = None

            if want_entry and shares == 0:
                alloc = cash * sizing_frac
                # Reserve cost from allocation
                gross_shares = alloc / (next_open * (1.0 + cost_rate))
                shares = gross_shares
                fill_notional = shares * next_open
                cost = fill_notional * cost_rate
                cash -= fill_notional + cost
                entry_price = float(next_open)
                entry_bar = i + 1
                peak_since_entry = float(next_open)

        # Position at end of bar i (pre-execution) was recorded at the top of
        # this iteration. Any execution at open_{i+1} will be reflected by
        # positions[i+1] on the next iteration.

    # Force-close any open position at final close for accounting (no slippage here,
    # it's an unrealised MTM). We intentionally do NOT synthesise a trade for this.
    equity_series = pd.Series(equity, index=prices.index, name="equity")
    positions_series = pd.Series(positions, index=prices.index, name="position")

    # Build trades DataFrame
    trades_df = pd.DataFrame(trades, columns=[
        "entry_date", "exit_date", "entry_price", "exit_price",
        "shares", "pnl", "return_pct", "exit_reason", "bars_held",
    ])

    # Attach indicator signals for auditability
    signals_out = signals_df.copy()
    signals_out["close"] = closes

    return {
        "signals": signals_out,
        "positions": positions_series.to_frame(),
        "equity": equity_series.to_frame(),
        "trades": trades_df,
    }


def stage_backtest(spec: dict[str, Any], prices: pd.DataFrame, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_backtest(spec, prices)

    sig_path = out_dir / "signals.csv"
    pos_path = out_dir / "positions.csv"
    eq_path = out_dir / "equity.csv"
    tr_path = out_dir / "trades.csv"

    res["signals"].to_csv(sig_path, float_format="%.6f")
    res["positions"].to_csv(pos_path)
    res["equity"].to_csv(eq_path, float_format="%.6f")
    res["trades"].to_csv(tr_path, index=False, float_format="%.6f")

    manifest = {
        "stage": "backtest",
        "stage_version": 1,
        "n_bars": int(res["equity"].shape[0]),
        "n_trades": int(res["trades"].shape[0]),
        "final_equity": float(res["equity"]["equity"].iloc[-1]),
        "signals_sha256": sha256_file(sig_path),
        "positions_sha256": sha256_file(pos_path),
        "equity_sha256": sha256_file(eq_path),
        "trades_sha256": sha256_file(tr_path),
    }
    write_json(out_dir / "stage3_manifest.json", manifest)
    return manifest
