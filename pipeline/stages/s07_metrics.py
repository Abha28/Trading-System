"""Stage 7 — METRICS_COMPUTED.

Reads the per-strategy ledger CSVs and computes the single global
`metrics.json` keyed by strategy id.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from engine.io import read_json, write_json
from engine.metrics import compute_metrics
from engine.validation import validate

from ..config import PipelineConfig
from ..paths import Paths


def run(paths: Paths, cfg: PipelineConfig) -> dict[str, Any]:
    strategies = read_json(paths.strategies_json)["strategies"]
    out: dict[str, Any] = {}
    for entry in strategies:
        sid = entry["id"]
        ld = paths.ledger_dir(sid)
        equity = pd.read_csv(ld / "equity.csv", parse_dates=["Date"], index_col="Date")["equity"]
        pos = pd.read_csv(ld / "positions.csv", parse_dates=["Date"], index_col="Date")["position"]
        trades = pd.read_csv(ld / "trades.csv") if (ld / "trades.csv").exists() else pd.DataFrame()
        bm = None
        bm_path = ld / "benchmark.csv"
        if bm_path.exists():
            bm_df = pd.read_csv(bm_path, parse_dates=["Date"], index_col="Date")
            if "Close" in bm_df.columns:
                bm = bm_df["Close"].reindex(equity.index).ffill()
        out[sid] = compute_metrics(
            equity, trades, pos,
            benchmark_close=bm, risk_free_annual=cfg.risk_free_annual,
        )

    doc = {"schema_version": "1.0.0", "strategies": out}
    validate(doc, "metrics")
    write_json(paths.metrics_json, doc)
    return {"n_metrics": len(out)}
