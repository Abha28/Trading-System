"""Deterministic performance metrics. Pure numpy/pandas, no RNG."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR = 252


def _round(x: Any, n: int = 8) -> float:
    if x is None:
        return float("nan")
    xf = float(x)
    if np.isnan(xf) or np.isinf(xf):
        return float("nan") if np.isnan(xf) else float("inf")
    return float(round(xf, n))


def _max_drawdown_duration(eq: pd.Series) -> int:
    """Longest run of bars from an equity peak until that peak is recovered
    (or end of series). Unit: bars.
    """
    peak_val = -np.inf
    peak_idx = 0
    max_dur = 0
    for i, v in enumerate(eq.to_numpy()):
        if v >= peak_val:
            cur_dur = i - peak_idx
            if cur_dur > max_dur:
                max_dur = cur_dur
            peak_val = v
            peak_idx = i
        else:
            cur_dur = i - peak_idx
            if cur_dur > max_dur:
                max_dur = cur_dur
    return int(max_dur)


def compute_metrics(
    equity: pd.Series,
    trades: pd.DataFrame,
    positions: pd.Series,
    benchmark_close: pd.Series | None = None,
    risk_free_annual: float = 0.0,
) -> dict[str, Any]:
    if len(equity) < 2:
        raise ValueError("equity series too short")
    eq = equity.astype(float)
    e0, eN = float(eq.iloc[0]), float(eq.iloc[-1])
    n = len(eq)

    total_return = eN / e0 - 1.0
    years = n / TRADING_DAYS_PER_YEAR
    cagr = (eN / e0) ** (1.0 / years) - 1.0 if years > 0 and eN > 0 else float("nan")

    daily_ret = eq.pct_change().dropna()
    vol_daily = float(daily_ret.std(ddof=1)) if len(daily_ret) > 1 else 0.0
    ann_vol = vol_daily * np.sqrt(TRADING_DAYS_PER_YEAR)

    rf_daily = (1.0 + risk_free_annual) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess = daily_ret - rf_daily
    if vol_daily > 0:
        sharpe = float(excess.mean() / vol_daily * np.sqrt(TRADING_DAYS_PER_YEAR))
    else:
        sharpe = float("nan")

    downside = excess[excess < 0]
    d_std = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
    sortino = float(excess.mean() / d_std * np.sqrt(TRADING_DAYS_PER_YEAR)) if d_std > 0 else float("nan")

    peak = eq.cummax()
    dd = eq / peak - 1.0
    max_dd = float(dd.min()) if len(dd) else 0.0
    max_dd_duration = _max_drawdown_duration(eq)

    calmar = (cagr / abs(max_dd)) if (max_dd < 0 and not np.isnan(cagr)) else float("nan")

    n_trades = int(len(trades))
    if n_trades > 0:
        wins = trades[trades["pnl"] > 0]
        losses = trades[trades["pnl"] <= 0]
        win_rate = float(len(wins) / n_trades)
        gross_profit = float(wins["pnl"].sum())
        gross_loss = float(-losses["pnl"].sum())
        profit_factor = (
            gross_profit / gross_loss if gross_loss > 0
            else float("inf") if gross_profit > 0 else float("nan")
        )
        avg_trade_return = float(trades["return_pct"].mean())
        avg_bars_held = float(trades["bars_held"].mean())
    else:
        win_rate = float("nan")
        profit_factor = float("nan")
        avg_trade_return = float("nan")
        avg_bars_held = float("nan")

    exposure = float(positions.astype(bool).mean())

    alpha_beta: dict[str, Any] = {}
    if benchmark_close is not None and len(benchmark_close) >= 2:
        bm = benchmark_close.astype(float).reindex(eq.index).ffill()
        bm_ret = bm.pct_change().dropna()
        common = daily_ret.index.intersection(bm_ret.index)
        if len(common) > 10:
            x = bm_ret.loc[common].to_numpy()
            y = daily_ret.loc[common].to_numpy()
            if x.std(ddof=1) > 0:
                beta = float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1))
                alpha_daily = float(y.mean() - beta * x.mean())
                alpha_annual = float(alpha_daily * TRADING_DAYS_PER_YEAR)
            else:
                beta = float("nan")
                alpha_annual = float("nan")
            bm_total = float(bm.iloc[-1] / bm.iloc[0] - 1.0)
            alpha_beta = {
                "beta": _round(beta),
                "alpha_annual": _round(alpha_annual),
                "benchmark_total_return": _round(bm_total),
                "excess_vs_benchmark": _round(total_return - bm_total),
            }

    out: dict[str, Any] = {
        "total_return": _round(total_return),
        "cagr": _round(cagr),
        "annualised_volatility": _round(ann_vol),
        "sharpe_ratio": _round(sharpe),
        "sortino_ratio": _round(sortino),
        "max_drawdown": _round(max_dd),
        "max_drawdown_duration_bars": int(max_dd_duration),
        "calmar_ratio": _round(calmar),
        "exposure": _round(exposure),
        "n_bars": int(n),
        "n_trades": n_trades,
        "win_rate": _round(win_rate),
        "profit_factor": _round(profit_factor),
        "avg_trade_return": _round(avg_trade_return),
        "avg_bars_held": _round(avg_bars_held),
        "initial_equity": _round(e0),
        "final_equity": _round(eN),
        "risk_free_annual": _round(risk_free_annual),
    }
    if alpha_beta:
        out["benchmark"] = alpha_beta
    return out
