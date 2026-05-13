"""Stage 9 — OPTIONAL_ROBUSTNESS_TESTS_COMPLETE.

Runs walk-forward, parameter sensitivity, and adversarial scenarios.
All deterministic, all via `engine.robustness`. Stage is gated by
`configs/pipeline.json: robustness_enabled`. When disabled, the three
artifacts are still written with empty content so downstream schema
checks remain green.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from engine.io import read_json, write_json
from engine.robustness import run_adversarial, run_parameter_sensitivity, run_walk_forward
from engine.validation import validate

from ..config import PipelineConfig
from ..paths import Paths


def _load_prices(paths: Paths, sid: str) -> pd.DataFrame:
    p = paths.ledger_dir(sid) / "prices.csv"
    return pd.read_csv(p, parse_dates=["Date"], index_col="Date")


def run(paths: Paths, cfg: PipelineConfig) -> dict[str, Any]:
    strategies = read_json(paths.strategies_json)["strategies"]
    wf: dict[str, Any] = {}
    sens: dict[str, Any] = {}
    adv: dict[str, Any] = {}

    for entry in strategies:
        sid = entry["id"]
        spec = read_json(paths.spec(sid))
        prices = _load_prices(paths, sid)

        if cfg.robustness_enabled:
            wf[sid] = run_walk_forward(spec, prices, n_folds=cfg.walk_forward_folds)
            sens[sid] = run_parameter_sensitivity(
                spec, prices, perturbations=cfg.sensitivity_perturbations,
            )
            adv[sid] = run_adversarial(spec, prices)
        else:
            # Emit minimal placeholder that still satisfies schema minimums.
            wf[sid] = {"method": "expanding_window", "n_folds": 0, "folds": [],
                       "aggregate": {"mean_test_return": float("nan"),
                                     "mean_test_sharpe": float("nan"),
                                     "worst_fold_drawdown": float("nan")}}
            sens[sid] = {"sweeps": [], "summary": {"n_sweeps": 0,
                                                    "return_range": [float("nan"), float("nan")],
                                                    "sharpe_range": [float("nan"), float("nan")]}}
            adv[sid] = {"scenarios": [{"id": "disabled",
                                        "description": "robustness_enabled=false",
                                        "total_return": float("nan"),
                                        "sharpe": float("nan"),
                                        "max_drawdown": float("nan"),
                                        "n_trades": 0}]}

    wf_doc = {"schema_version": "1.0.0", "strategies": wf}
    sens_doc = {"schema_version": "1.0.0", "strategies": sens}
    adv_doc = {"schema_version": "1.0.0", "strategies": adv}
    validate(wf_doc, "walk_forward")
    validate(sens_doc, "parameter_sensitivity")
    validate(adv_doc, "adversarial_scenarios")
    write_json(paths.walk_forward, wf_doc)
    write_json(paths.parameter_sensitivity, sens_doc)
    write_json(paths.adversarial_scenarios, adv_doc)
    return {"robustness_enabled": cfg.robustness_enabled, "n_strategies": len(strategies)}
