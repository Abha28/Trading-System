"""Map a rule dict to a boolean pandas Series signal.

Path-dependent exits (stop_loss, take_profit, trailing_stop, time_exit)
return an all-False placeholder; they are handled inside the main loop
in `engine.backtest.engine` because they depend on trade state.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from ..indicators import ema, rolling_high, rolling_low, rsi_wilder, sma


def rule_signal(rule: dict[str, Any], close: pd.Series) -> pd.Series:
    t = rule["type"]
    idx = close.index
    if t == "sma_crossover":
        fast = sma(close, rule["fast"])
        slow = sma(close, rule["slow"])
        cond = (fast > slow) if rule["direction"] == "above" else (fast < slow)
        return cond.fillna(False)
    if t == "ema_crossover":
        fast = ema(close, rule["fast"])
        slow = ema(close, rule["slow"])
        cond = (fast > slow) if rule["direction"] == "above" else (fast < slow)
        return cond.fillna(False)
    if t == "rsi_threshold":
        r = rsi_wilder(close, rule["period"])
        cond = (r < rule["threshold"]) if rule["direction"] == "below" else (r > rule["threshold"])
        return cond.fillna(False)
    if t == "price_breakout":
        if rule["direction"] == "above":
            return (close > rolling_high(close, rule["lookback"])).fillna(False)
        return (close < rolling_low(close, rule["lookback"])).fillna(False)
    if t in ("stop_loss", "take_profit", "trailing_stop", "time_exit"):
        return pd.Series(False, index=idx)
    raise ValueError(f"Unknown rule type: {t}")


def combine(signals: list[pd.Series], logic: str) -> pd.Series:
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
