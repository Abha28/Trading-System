"""Stage-8 helper: LLM reads spec + metrics, emits a schema-validated critique.

Never recomputes metrics. Schema rejects any attempt by the model to return
raw numeric metric fields at the top level.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from engine.validation import validate

from .call_log import LLMCallLogger
from .client import LLMClient


_PROMPT_PATH = Path(__file__).parent / "prompts" / "critique.md"


def _load_prompt() -> str:
    with open(_PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read()


def critique_one(
    spec: dict[str, Any],
    metrics: dict[str, Any],
    client: LLMClient,
    logger: LLMCallLogger,
    *,
    strategy_id: str,
) -> dict[str, Any]:
    system = _load_prompt()
    user = json.dumps({"spec": spec, "metrics": metrics}, sort_keys=True)

    t0 = time.perf_counter()
    raw = client.complete_json(system, user)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    valid_json = True
    valid_schema = False
    try:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            valid_json = False
            logger.record(
                stage="s08_critique", strategy_id=strategy_id,
                provider=client.provider, model=client.model,
                system=system, user=user, response=raw,
                response_valid_json=False, response_valid_schema=False,
                latency_ms=latency_ms,
            )
            raise ValueError(f"Critique: invalid JSON: {e}") from e

        # Wrap single critique in map for schema validation.
        validate({"schema_version": "1.0.0", "strategies": {strategy_id: parsed}}, "critique")
        valid_schema = True
    finally:
        logger.record(
            stage="s08_critique", strategy_id=strategy_id,
            provider=client.provider, model=client.model,
            system=system, user=user, response=raw,
            response_valid_json=valid_json, response_valid_schema=valid_schema,
            latency_ms=latency_ms,
        )
    return parsed
