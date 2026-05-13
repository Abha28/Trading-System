"""Robustness modules: walk_forward, sensitivity, adversarial shapes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine.robustness import run_adversarial, run_parameter_sensitivity, run_walk_forward


_SPEC = {
    "schema_version": "1.0.0",
    "name": "t", "description": "t", "universe": ["TEST"], "timeframe": "1d",
    "start_date": "2020-01-02", "end_date": "2022-12-31",
    "entry_rules": [{"type": "sma_crossover", "fast": 5, "slow": 20, "direction": "above"}],
    "exit_rules":  [{"type": "sma_crossover", "fast": 5, "slow": 20, "direction": "below"}],
    "entry_logic": "all", "exit_logic": "any",
    "position_sizing": {"type": "fixed_fraction", "value": 1.0},
    "costs": {"commission_bps": 1.0, "slippage_bps": 2.0},
    "initial_capital": 100000.0, "benchmark": None, "direction": "long",
}


def _prices(n: int = 500) -> pd.DataFrame:
    idx = pd.bdate_range(start="2020-01-02", periods=n)
    close = 100.0 + np.cumsum(np.linspace(-0.02, 0.03, n))
    open_ = np.concatenate([[close[0]], close[:-1]])
    return pd.DataFrame({
        "Open": open_, "High": np.maximum(open_, close), "Low": np.minimum(open_, close),
        "Close": close, "Adj Close": close, "Volume": np.ones(n) * 1e6,
    }, index=idx)


def test_walk_forward_shape():
    out = run_walk_forward(_SPEC, _prices(500), n_folds=3)
    assert out["method"] == "expanding_window"
    assert out["n_folds"] >= 1
    assert len(out["folds"]) == out["n_folds"]
    for f in out["folds"]:
        assert f["train_start"] <= f["train_end"] <= f["test_start"] <= f["test_end"]
    assert "aggregate" in out


def test_parameter_sensitivity_produces_sweeps():
    out = run_parameter_sensitivity(_SPEC, _prices(300))
    assert out["summary"]["n_sweeps"] >= 1
    # Every sweep has the mandated keys.
    keys = {"rule_index", "rule_type", "field", "base_value",
            "perturbation_pct", "perturbed_value",
            "total_return", "sharpe", "max_drawdown", "n_trades"}
    for s in out["sweeps"]:
        assert keys.issubset(s)


def test_adversarial_includes_baseline_and_costs():
    out = run_adversarial(_SPEC, _prices(300))
    ids = [s["id"] for s in out["scenarios"]]
    assert "baseline" in ids
    assert "costs_2x" in ids
    assert "costs_5x" in ids
    assert any(i.startswith("gap_") for i in ids)
