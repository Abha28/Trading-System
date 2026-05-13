"""Shared helpers for robustness tests (no LLM, no IO)."""
from __future__ import annotations

import copy
from typing import Any

import pandas as pd

from ..backtest import run_backtest
from ..metrics import compute_metrics


def backtest_metrics(spec: dict[str, Any], prices: pd.DataFrame) -> dict[str, Any]:
    """Run a backtest and return a small metrics dict.

    No benchmark is used here — robustness tests are self-contained relative
    to the strategy's own equity curve.
    """
    res = run_backtest(spec, prices)
    m = compute_metrics(
        res["equity"]["equity"], res["trades"], res["positions"]["position"],
    )
    return {
        "total_return": m["total_return"],
        "sharpe": m["sharpe_ratio"],
        "max_drawdown": m["max_drawdown"],
        "n_trades": m["n_trades"],
    }


def deepcopy_spec(spec: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(spec)
