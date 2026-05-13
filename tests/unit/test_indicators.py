"""Sanity checks on indicator implementations."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.indicators import ema, rolling_high, rolling_low, rsi_wilder, sma


def _series(values) -> pd.Series:
    return pd.Series(values, index=pd.RangeIndex(len(values)), dtype=float)


def test_sma_shape_and_nan_warmup():
    s = _series(range(10))
    out = sma(s, 3)
    assert out.isna().sum() == 2
    assert out.iloc[2] == 1.0  # (0+1+2)/3


def test_ema_recursive():
    s = _series([10.0, 11.0, 12.0, 13.0, 14.0])
    out = ema(s, 3)
    # alpha = 2/(3+1) = 0.5. With adjust=False, the recursion runs from idx 0
    # seeded at the first value (10.0); values before min_periods are masked:
    #   EMA[0] = 10.00 (NaN, warmup)
    #   EMA[1] = 0.5*11 + 0.5*10.00 = 10.50 (NaN, warmup)
    #   EMA[2] = 0.5*12 + 0.5*10.50 = 11.25 (first reported)
    #   EMA[3] = 0.5*13 + 0.5*11.25 = 12.125
    #   EMA[4] = 0.5*14 + 0.5*12.125 = 13.0625
    assert out.iloc[2] == pytest.approx(11.25)
    assert out.iloc[3] == pytest.approx(12.125)
    assert out.iloc[4] == pytest.approx(13.0625)


def test_rsi_wilder_bounds():
    s = _series(np.linspace(100, 110, 30))
    r = rsi_wilder(s, 14)
    finite = r.dropna()
    assert (finite >= 0).all() and (finite <= 100).all()
    assert (finite.iloc[-5:] > 50).all()


def test_rolling_high_low_exclude_current_bar():
    s = _series([1, 2, 3, 4, 5])
    hi = rolling_high(s, 2)
    # At idx 2, prior 2-bar window is [1,2] -> max 2.
    assert hi.iloc[2] == 2.0
    lo = rolling_low(s, 2)
    assert lo.iloc[2] == 1.0
