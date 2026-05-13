"""Determinism + correctness tests for metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.metrics import compute_metrics


def _make_series(values, start="2020-01-02"):
    idx = pd.bdate_range(start=start, periods=len(values))
    return pd.Series(values, index=idx, name="equity")


def test_flat_equity_zero_return():
    eq = _make_series([100.0] * 252)
    pos = pd.Series([1] * 252, index=eq.index)
    trades = pd.DataFrame()
    m = compute_metrics(eq, trades, pos)
    assert m["total_return"] == 0.0
    assert np.isnan(m["sharpe_ratio"]) or m["sharpe_ratio"] == 0.0
    assert m["max_drawdown"] == 0.0
    assert m["n_trades"] == 0


def test_monotonic_growth_positive_sharpe():
    n = 252
    # ~10% annual linear growth
    eq = _make_series(np.linspace(100.0, 110.0, n))
    pos = pd.Series([1] * n, index=eq.index)
    trades = pd.DataFrame()
    m = compute_metrics(eq, trades, pos)
    assert m["total_return"] == pytest.approx(0.10, abs=1e-8)
    assert m["sharpe_ratio"] > 0
    assert m["max_drawdown"] == 0.0


def test_drawdown_and_duration():
    # 100 -> 120 -> 90 -> 130
    values = [100.0, 110.0, 120.0, 110.0, 100.0, 90.0, 95.0, 110.0, 130.0]
    eq = _make_series(values)
    pos = pd.Series([1] * len(values), index=eq.index)
    trades = pd.DataFrame()
    m = compute_metrics(eq, trades, pos)
    # peak=120 at idx 2, trough=90 at idx 5 -> dd = 90/120 - 1 = -0.25
    assert m["max_drawdown"] == pytest.approx(-0.25, abs=1e-8)
    # duration from peak (idx 2) to last below-peak bar before recovery.
    # eq>=120 recovers at idx 8 (130). Duration bars = 8 - 2 = 6.
    assert m["max_drawdown_duration_bars"] == 6


def test_determinism_repeated_runs():
    import json
    rng = np.random.default_rng(42)
    # Seeded synthetic equity; ensures recomputation is byte-identical
    series = 100.0 + np.cumsum(rng.normal(0.05, 1.0, 500))
    eq = _make_series(series)
    pos = pd.Series([1] * 500, index=eq.index)
    trades = pd.DataFrame()
    m1 = compute_metrics(eq, trades, pos)
    m2 = compute_metrics(eq, trades, pos)
    # NaN != NaN under ==, so compare via canonical JSON (sorted, default=str)
    s1 = json.dumps(m1, sort_keys=True, default=str)
    s2 = json.dumps(m2, sort_keys=True, default=str)
    assert s1 == s2


def test_trade_stats():
    eq = _make_series([100.0] * 10)
    pos = pd.Series([1] * 10, index=eq.index)
    trades = pd.DataFrame({
        "pnl": [10.0, -5.0, 20.0, -30.0],
        "return_pct": [0.10, -0.05, 0.20, -0.30],
        "bars_held": [5, 3, 10, 2],
    })
    m = compute_metrics(eq, trades, pos)
    assert m["n_trades"] == 4
    assert m["win_rate"] == pytest.approx(0.5, abs=1e-8)
    # gross profit = 30, gross loss = 35 -> pf = 30/35
    assert m["profit_factor"] == pytest.approx(30.0 / 35.0, abs=1e-8)
