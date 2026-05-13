"""Backtest correctness + determinism (no network)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine.backtest import run_backtest


BASE_SPEC = {
    "schema_version": "1.0.0",
    "name": "test",
    "description": "test",
    "universe": ["TEST"],
    "timeframe": "1d",
    "start_date": "2020-01-02",
    "end_date": "2021-12-31",
    "entry_rules": [{"type": "sma_crossover", "fast": 5, "slow": 20, "direction": "above"}],
    "exit_rules":  [{"type": "sma_crossover", "fast": 5, "slow": 20, "direction": "below"}],
    "entry_logic": "all",
    "exit_logic": "any",
    "position_sizing": {"type": "fixed_fraction", "value": 1.0},
    "costs": {"commission_bps": 1.0, "slippage_bps": 2.0},
    "initial_capital": 100000.0,
    "benchmark": None,
    "direction": "long",
}


def _ramp(n: int = 300, start: float = 100.0, step: float = 0.5) -> pd.DataFrame:
    idx = pd.bdate_range(start="2020-01-02", periods=n)
    close = start + np.arange(n) * step
    open_ = np.concatenate([[close[0]], close[:-1]])
    return pd.DataFrame({
        "Open": open_, "High": np.maximum(open_, close), "Low": np.minimum(open_, close),
        "Close": close, "Adj Close": close, "Volume": np.ones(n) * 1e6,
    }, index=idx)


def test_ramp_produces_entry_and_profit():
    res = run_backtest(BASE_SPEC, _ramp(300))
    assert float(res["equity"]["equity"].iloc[-1]) > float(res["equity"]["equity"].iloc[0])
    assert int(res["positions"]["position"].sum()) > 50


def test_determinism_of_backtest():
    prices = _ramp(250)
    r1 = run_backtest(BASE_SPEC, prices)
    r2 = run_backtest(BASE_SPEC, prices)
    pd.testing.assert_frame_equal(r1["equity"], r2["equity"])
    pd.testing.assert_frame_equal(r1["positions"], r2["positions"])
    pd.testing.assert_frame_equal(r1["signals"], r2["signals"])
    pd.testing.assert_frame_equal(r1["trades"], r2["trades"])


def test_stop_loss_triggers_exit():
    n = 120
    idx = pd.bdate_range(start="2020-01-02", periods=n)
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
    spec["exit_rules"] = [{"type": "stop_loss", "pct": 0.05}]
    trades = run_backtest(spec, prices)["trades"]
    assert len(trades) >= 1
    assert (trades["exit_reason"] == "stop_loss").any()


def test_no_lookahead():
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
    pos = run_backtest(spec, prices)["positions"]["position"].to_numpy()
    # Breakout fires at bar 30 (close=110 > prior 5d high=100). Execution is
    # at open_{31}, so positions[30] should be 0 and positions[31] should be 1.
    assert pos[30] == 0
    assert pos[31] == 1
