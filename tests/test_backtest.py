"""Backtest correctness + determinism tests (no network)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import run_backtest


def _ramp_prices(n: int = 300, start: float = 100.0, step: float = 0.5) -> pd.DataFrame:
    idx = pd.bdate_range(start="2020-01-02", periods=n)
    close = start + np.arange(n) * step
    open_ = close.copy()  # execute at same-day open == close equivalent for determinism
    # Shift so open_{t+1} is slightly different from close_t to exercise exec model.
    open_ = np.concatenate([[close[0]], close[:-1]])  # open_t = close_{t-1}
    return pd.DataFrame({
        "Open": open_,
        "High": np.maximum(open_, close),
        "Low": np.minimum(open_, close),
        "Close": close,
        "Adj Close": close,
        "Volume": np.ones(n) * 1e6,
    }, index=idx)


BASE_SPEC = {
    "name": "test_sma",
    "description": "test",
    "universe": ["TEST"],
    "timeframe": "1d",
    "start_date": "2020-01-02",
    "end_date": "2021-12-31",
    "entry_rules": [{"type": "sma_crossover", "fast": 5, "slow": 20, "direction": "above"}],
    "exit_rules": [{"type": "sma_crossover", "fast": 5, "slow": 20, "direction": "below"}],
    "entry_logic": "all",
    "exit_logic": "any",
    "position_sizing": {"type": "fixed_fraction", "value": 1.0},
    "costs": {"commission_bps": 1.0, "slippage_bps": 2.0},
    "initial_capital": 100000.0,
    "benchmark": None,
    "direction": "long",
}


def test_ramp_produces_entry_and_profit():
    prices = _ramp_prices(300)
    res = run_backtest(BASE_SPEC, prices)
    eq = res["equity"]["equity"]
    # On a monotonic ramp, trend-following with fast<slow should go long and stay.
    assert float(eq.iloc[-1]) > float(eq.iloc[0])
    # Positions should activate after warm-up
    assert int(res["positions"]["position"].sum()) > 50


def test_determinism_of_backtest():
    prices = _ramp_prices(250)
    r1 = run_backtest(BASE_SPEC, prices)
    r2 = run_backtest(BASE_SPEC, prices)
    pd.testing.assert_frame_equal(r1["equity"], r2["equity"])
    pd.testing.assert_frame_equal(r1["positions"], r2["positions"])
    pd.testing.assert_frame_equal(r1["signals"], r2["signals"])
    pd.testing.assert_frame_equal(r1["trades"], r2["trades"])


def test_stop_loss_triggers_exit():
    # Down-ramp, with entry from breakout above then stop loss should fire.
    n = 120
    idx = pd.bdate_range(start="2020-01-02", periods=n)
    # Up for 30 bars, then crash.
    close = np.concatenate([
        np.linspace(100.0, 130.0, 30),
        np.linspace(130.0, 80.0, n - 30),
    ])
    open_ = np.concatenate([[close[0]], close[:-1]])
    prices = pd.DataFrame({
        "Open": open_, "High": np.maximum(open_, close), "Low": np.minimum(open_, close),
        "Close": close, "Adj Close": close, "Volume": np.ones(n),
    }, index=idx)
    spec = dict(BASE_SPEC)
    spec["entry_rules"] = [{"type": "price_breakout", "lookback": 10, "direction": "above"}]
    # Use ONLY stop_loss as exit so we isolate stop-loss behaviour. The engine
    # prioritises stop_loss over indicator exits on the same bar anyway, but
    # in this scenario the indicator exit can fire earlier during the crash.
    spec["exit_rules"] = [{"type": "stop_loss", "pct": 0.05}]
    res = run_backtest(spec, prices)
    trades = res["trades"]
    assert len(trades) >= 1
    assert (trades["exit_reason"] == "stop_loss").any()


def test_no_lookahead():
    # Signals must only use information up to bar t, executed at open t+1.
    # Construct a case where close_t triggers entry; position must become 1 at t+1, not t.
    n = 60
    idx = pd.bdate_range(start="2020-01-02", periods=n)
    close = np.concatenate([np.full(30, 100.0), np.full(30, 110.0)])
    open_ = np.concatenate([[close[0]], close[:-1]])
    prices = pd.DataFrame({
        "Open": open_, "High": close, "Low": close, "Close": close,
        "Adj Close": close, "Volume": np.ones(n),
    }, index=idx)
    spec = dict(BASE_SPEC)
    spec["entry_rules"] = [{"type": "price_breakout", "lookback": 5, "direction": "above"}]
    spec["exit_rules"] = [{"type": "price_breakout", "lookback": 5, "direction": "below"}]
    res = run_backtest(spec, prices)
    pos = res["positions"]["position"].to_numpy()
    # breakout fires on first bar where close>prior 5d high, i.e., index 30 (close 110 vs prior 100 high)
    # Entry executes at open_{31}. So pos[30]==0, pos[31]==1 expected in our model.
    assert pos[30] == 0
    assert pos[31] == 1
