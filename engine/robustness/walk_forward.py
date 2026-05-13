"""Expanding-window walk-forward evaluation.

For a series of length N, we split into `n_folds` equal out-of-sample chunks
at the END. Each fold:
  - train range: start .. test_start - 1
  - test  range: test_start .. test_end
The strategy is re-run on the TEST slice with the same spec (no re-fitting:
this pipeline has no learnable parameters). Metrics come from the test slice.

This is a robustness diagnostic, not parameter fitting.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ._common import backtest_metrics


def run_walk_forward(
    spec: dict[str, Any],
    prices: pd.DataFrame,
    *,
    n_folds: int = 4,
) -> dict[str, Any]:
    if len(prices) < n_folds * 30:
        n_folds = max(2, len(prices) // 60)

    n = len(prices)
    fold_size = n // (n_folds + 1)  # first chunk reserved as initial training
    folds = []
    returns: list[float] = []
    sharpes: list[float] = []
    drawdowns: list[float] = []

    for k in range(1, n_folds + 1):
        train_end_idx = k * fold_size
        test_end_idx = (k + 1) * fold_size if k < n_folds else n
        if test_end_idx - train_end_idx < 10:
            continue
        test_slice = prices.iloc[train_end_idx:test_end_idx]
        m = backtest_metrics(spec, test_slice)
        folds.append({
            "fold": k,
            "train_start": prices.index[0].strftime("%Y-%m-%d"),
            "train_end":   prices.index[train_end_idx - 1].strftime("%Y-%m-%d"),
            "test_start":  prices.index[train_end_idx].strftime("%Y-%m-%d"),
            "test_end":    prices.index[test_end_idx - 1].strftime("%Y-%m-%d"),
            "test_total_return": m["total_return"],
            "test_sharpe":       m["sharpe"],
            "test_max_drawdown": m["max_drawdown"],
            "test_n_trades":     m["n_trades"],
        })
        if not (isinstance(m["total_return"], float) and np.isnan(m["total_return"])):
            returns.append(float(m["total_return"]))
        if not (isinstance(m["sharpe"], float) and np.isnan(m["sharpe"])):
            sharpes.append(float(m["sharpe"]))
        if not (isinstance(m["max_drawdown"], float) and np.isnan(m["max_drawdown"])):
            drawdowns.append(float(m["max_drawdown"]))

    aggregate = {
        "mean_test_return": float(np.mean(returns)) if returns else float("nan"),
        "mean_test_sharpe": float(np.mean(sharpes)) if sharpes else float("nan"),
        "worst_fold_drawdown": float(min(drawdowns)) if drawdowns else float("nan"),
    }
    return {
        "method": "expanding_window",
        "n_folds": len(folds),
        "folds": folds,
        "aggregate": aggregate,
    }
