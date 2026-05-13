"""Deterministic indicator implementations (pure numpy/pandas)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    # adjust=False => recursive EMA, standard for trading
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi_wilder(series: pd.Series, period: int) -> pd.Series:
    """Classic Wilder's RSI. Deterministic, vectorised."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    # Wilder smoothing = EMA with alpha=1/period
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss==0, RSI is 100 by convention; when avg_gain==0 and avg_loss==0, undefined (NaN).
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain == 0)), np.nan)
    return rsi


def rolling_high(series: pd.Series, lookback: int) -> pd.Series:
    # Exclude current bar so 'breakout above' means strictly above prior window.
    return series.shift(1).rolling(window=lookback, min_periods=lookback).max()


def rolling_low(series: pd.Series, lookback: int) -> pd.Series:
    return series.shift(1).rolling(window=lookback, min_periods=lookback).min()
