"""Stage 3 — STRATEGIES_FORMALISED.  [LLM stage]

For each strategy in strategies.json, call the formalise helper in `llm/`
and write `artifacts/specs/<sid>.json` + `artifacts/specs/<sid>.ambiguities.json`.
"""
from __future__ import annotations

from typing import Any

from engine.io import read_json, write_json
from llm.call_log import LLMCallLogger
from llm.client import LLMClient
from llm.formalise import formalise

from ..paths import Paths


def run(paths: Paths, client: LLMClient, logger: LLMCallLogger) -> dict[str, Any]:
    strategies = read_json(paths.strategies_json)["strategies"]
    specs: dict[str, Any] = {}
    for entry in strategies:
        sid = entry["id"]
        text = entry["text"]
        spec, ambiguities = formalise(text, client, logger, strategy_id=sid)
        write_json(paths.spec(sid), spec)
        write_json(paths.ambiguities(sid), ambiguities)
        specs[sid] = {"spec": str(paths.spec(sid)),
                      "ambiguities": str(paths.ambiguities(sid))}
    return {"n_specs": len(specs), "strategies": specs}
