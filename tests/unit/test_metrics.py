"""Correctness + determinism of engine.metrics."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from engine.metrics import compute_metrics


def _eq(values, start="2020-01-02") -> pd.Series:
    idx = pd.bdate_range(start=start, periods=len(values))
    return pd.Series(values, index=idx, name="equity")


def test_flat_equity_zero_return():
    eq = _eq([100.0] * 252)
    pos = pd.Series([1] * 252, index=eq.index)
    m = compute_metrics(eq, pd.DataFrame(), pos)
    assert m["total_return"] == 0.0
    assert m["max_drawdown"] == 0.0
    assert m["n_trades"] == 0


def test_monotonic_growth_positive_sharpe():
    n = 252
    eq = _eq(np.linspace(100.0, 110.0, n))
    pos = pd.Series([1] * n, index=eq.index)
    m = compute_metrics(eq, pd.DataFrame(), pos)
    assert m["total_return"] == pytest.approx(0.10, abs=1e-8)
    assert m["sharpe_ratio"] > 0
    assert m["max_drawdown"] == 0.0


def test_drawdown_and_duration():
    values = [100.0, 110.0, 120.0, 110.0, 100.0, 90.0, 95.0, 110.0, 130.0]
    eq = _eq(values)
    pos = pd.Series([1] * len(values), index=eq.index)
    m = compute_metrics(eq, pd.DataFrame(), pos)
    assert m["max_drawdown"] == pytest.approx(-0.25, abs=1e-8)
    # Peak at idx 2 (120), recovered at idx 8 (130 >= 120) -> duration = 6.
    assert m["max_drawdown_duration_bars"] == 6


def test_determinism_repeated_runs():
    rng = np.random.default_rng(42)
    series = 100.0 + np.cumsum(rng.normal(0.05, 1.0, 500))
    eq = _eq(series)
    pos = pd.Series([1] * 500, index=eq.index)
    m1 = compute_metrics(eq, pd.DataFrame(), pos)
    m2 = compute_metrics(eq, pd.DataFrame(), pos)
    assert json.dumps(m1, sort_keys=True, default=str) == json.dumps(m2, sort_keys=True, default=str)


def test_trade_stats():
    eq = _eq([100.0] * 10)
    pos = pd.Series([1] * 10, index=eq.index)
    trades = pd.DataFrame({
        "pnl": [10.0, -5.0, 20.0, -30.0],
        "return_pct": [0.10, -0.05, 0.20, -0.30],
        "bars_held": [5, 3, 10, 2],
    })
    m = compute_metrics(eq, trades, pos)
    assert m["n_trades"] == 4
    assert m["win_rate"] == pytest.approx(0.5, abs=1e-8)
    assert m["profit_factor"] == pytest.approx(30.0 / 35.0, abs=1e-8)
