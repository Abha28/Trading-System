"""Parameter-sensitivity sweep.

For each tunable parameter in entry/exit rules, perturb by a fixed set of
percentages and re-run the backtest. Reports the resulting total_return,
sharpe, max_drawdown, n_trades. Deterministic.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ._common import backtest_metrics, deepcopy_spec

# Fields that are meaningfully perturbable, and their numeric type.
_SWEEPABLE: dict[str, type] = {
    "fast": int, "slow": int, "period": int, "lookback": int,
    "threshold": float, "pct": float, "bars": int,
}

# Default perturbations (symmetric, deterministic).
_DEFAULT_PERTURBATIONS = (-0.25, -0.10, 0.10, 0.25)


def _perturb(value: Any, pct: float, kind: type) -> Any:
    new = value * (1.0 + pct)
    if kind is int:
        return max(2, int(round(new)))
    return float(new)


def _ensure_slow_gt_fast(rule: dict[str, Any]) -> bool:
    if rule["type"] in ("sma_crossover", "ema_crossover"):
        return int(rule["fast"]) < int(rule["slow"])
    return True


def run_parameter_sensitivity(
    spec: dict[str, Any],
    prices: pd.DataFrame,
    perturbations: tuple[float, ...] = _DEFAULT_PERTURBATIONS,
) -> dict[str, Any]:
    sweeps: list[dict[str, Any]] = []

    for bucket in ("entry_rules", "exit_rules"):
        for i, rule in enumerate(spec[bucket]):
            for field, kind in _SWEEPABLE.items():
                if field not in rule:
                    continue
                base = rule[field]
                for pct in perturbations:
                    trial = deepcopy_spec(spec)
                    new_val = _perturb(base, pct, kind)
                    trial[bucket][i][field] = new_val
                    if not _ensure_slow_gt_fast(trial[bucket][i]):
                        continue
                    try:
                        m = backtest_metrics(trial, prices)
                    except Exception:
                        continue
                    sweeps.append({
                        "rule_index": i,
                        "rule_type":  rule["type"],
                        "field":      field,
                        "base_value": base,
                        "perturbation_pct": float(pct),
                        "perturbed_value":  new_val,
                        "total_return": m["total_return"],
                        "sharpe":       m["sharpe"],
                        "max_drawdown": m["max_drawdown"],
                        "n_trades":     m["n_trades"],
                    })

    rets = [s["total_return"] for s in sweeps
            if isinstance(s["total_return"], float) and not np.isnan(s["total_return"])]
    sharpes = [s["sharpe"] for s in sweeps
               if isinstance(s["sharpe"], float) and not np.isnan(s["sharpe"])]
    summary = {
        "n_sweeps": len(sweeps),
        "return_range": [float(min(rets)) if rets else float("nan"),
                         float(max(rets)) if rets else float("nan")],
        "sharpe_range": [float(min(sharpes)) if sharpes else float("nan"),
                         float(max(sharpes)) if sharpes else float("nan")],
    }
    return {"sweeps": sweeps, "summary": summary}
