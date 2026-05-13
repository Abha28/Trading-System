"""Stage 12 — RESULTS_FINALISED.

Writes `run_manifest.json` with hashes for every artifact, the LLM
provider/model, the full stage list, and the redacted config.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any

from engine.io import read_json, sha256_file, write_json
from engine.validation import validate

from ..config import PipelineConfig
from ..paths import Paths
from ..state import STAGE_NAMES


def _iso_utc() -> str:
    return (_dt.datetime.now(_dt.timezone.utc)
            .replace(microsecond=0).isoformat().replace("+00:00", "Z"))


def _hash_if_exists(p: Path) -> str | None:
    return sha256_file(p) if p.exists() else None


def run(paths: Paths, cfg: PipelineConfig, *, llm_provider: str, llm_model: str) -> dict[str, Any]:
    strategies = read_json(paths.strategies_json)["strategies"]

    artifact_hashes: dict[str, str] = {}
    for p in [
        paths.strategies_json,
        paths.data_manifest,
        paths.metrics_json,
        paths.critiques_json,
        paths.walk_forward,
        paths.parameter_sensitivity,
        paths.adversarial_scenarios,
        paths.llm_calls,
        paths.validation,
        paths.comparative_brief,
    ]:
        h = _hash_if_exists(p)
        if h is not None:
            artifact_hashes[p.name] = h

    per_strategy: dict[str, Any] = {}
    for entry in strategies:
        sid = entry["id"]
        ld = paths.ledger_dir(sid)
        per_strategy[sid] = {
            "spec": _hash_if_exists(paths.spec(sid)),
            "ambiguities": _hash_if_exists(paths.ambiguities(sid)),
            "prices": _hash_if_exists(ld / "prices.csv"),
            "signals": _hash_if_exists(ld / "signals.csv"),
            "positions": _hash_if_exists(ld / "positions.csv"),
            "equity": _hash_if_exists(ld / "equity.csv"),
            "trades": _hash_if_exists(ld / "trades.csv"),
            "ledger_manifest": _hash_if_exists(ld / "ledger_manifest.json"),
            "report": _hash_if_exists(paths.report(sid)),
        }

    manifest = {
        "schema_version": "1.0.0",
        "timestamp_utc": _iso_utc(),
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "stages_completed": STAGE_NAMES,
        "artifact_hashes": artifact_hashes,
        "config_snapshot": cfg.redacted(),
        "per_strategy": per_strategy,
    }
    validate(manifest, "run_manifest")
    write_json(paths.run_manifest, manifest)
    return manifest
