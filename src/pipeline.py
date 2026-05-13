"""End-to-end pipeline orchestrator.

Stages (strictly sequential):
  1. formalize       LLM
  2. data            deterministic
  3. backtest        deterministic
  4. metrics         deterministic
  5. critique        LLM
  6. validate        deterministic

Each stage writes its own manifest + artifacts. A final run_manifest.json
aggregates artifact hashes so running twice with the same inputs yields the
same hashes (excluding the 'timestamp' field, which is informational only).
"""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path
from typing import Any

from .backtest import stage_backtest
from .critique import stage_critique
from .data import stage_data
from .formalize import formalize
from .io_utils import read_json, read_text, write_json
from .llm import LLMClient, get_client
from .metrics import stage_metrics
from .validate import validate_run


def _slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", name.strip().lower()).strip("_")
    return s or "strategy"


def run_pipeline(
    informal_text: str,
    out_root: Path,
    *,
    strategy_id: str | None = None,
    client: LLMClient | None = None,
    risk_free_annual: float = 0.0,
) -> dict[str, Any]:
    client = client or get_client("auto")
    sid = strategy_id or _slugify(informal_text.splitlines()[0] if informal_text.strip() else "strategy")
    out_dir = out_root / sid
    out_dir.mkdir(parents=True, exist_ok=True)

    manifests: dict[str, Any] = {}

    # Stage 1
    manifests["stage1_formalize"] = formalize(informal_text, client, out_dir)
    spec = read_json(out_dir / "spec.json")

    # Stage 2
    manifests["stage2_data"] = stage_data(spec, out_dir)

    # Stage 3
    import pandas as pd  # local import keeps cold-start fast
    prices = pd.read_csv(out_dir / "prices.csv", parse_dates=["Date"], index_col="Date")
    manifests["stage3_backtest"] = stage_backtest(spec, prices, out_dir)

    # Stage 4
    manifests["stage4_metrics"] = stage_metrics(out_dir, risk_free_annual=risk_free_annual)

    # Stage 5
    manifests["stage5_critique"] = stage_critique(out_dir, client)

    # Stage 6
    manifests["stage6_validate"] = validate_run(out_dir, risk_free_annual=risk_free_annual)

    run_manifest = {
        "strategy_id": sid,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "llm_provider": client.provider,
        "llm_model": client.model,
        "stages": manifests,
    }
    write_json(out_dir / "run_manifest.json", run_manifest)
    return run_manifest


def run_from_file(path: Path, out_root: Path, **kwargs: Any) -> dict[str, Any]:
    text = read_text(path)
    sid = kwargs.pop("strategy_id", None) or _slugify(path.stem)
    return run_pipeline(text, out_root, strategy_id=sid, **kwargs)
