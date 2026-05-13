"""Stage 8 — STRATEGIES_CRITIQUED.  [LLM stage]

For each strategy, send spec+metrics to the LLM and write critiques.json.
"""
from __future__ import annotations

from typing import Any

from engine.io import read_json, write_json
from engine.validation import validate
from llm.call_log import LLMCallLogger
from llm.client import LLMClient
from llm.critique import critique_one

from ..paths import Paths


def run(paths: Paths, client: LLMClient, logger: LLMCallLogger) -> dict[str, Any]:
    strategies = read_json(paths.strategies_json)["strategies"]
    metrics_all = read_json(paths.metrics_json)["strategies"]

    critiques: dict[str, Any] = {}
    for entry in strategies:
        sid = entry["id"]
        spec = read_json(paths.spec(sid))
        metrics = metrics_all[sid]
        critiques[sid] = critique_one(spec, metrics, client, logger, strategy_id=sid)

    doc = {"schema_version": "1.0.0", "strategies": critiques}
    validate(doc, "critique")
    write_json(paths.critiques_json, doc)
    return {"n_critiques": len(critiques)}
