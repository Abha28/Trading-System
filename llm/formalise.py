"""Stage-3 helper: prompt the LLM, parse, schema-gate, and enforce invariants.

This module never computes numerical metrics. It only:
  1. builds the prompt,
  2. calls the LLM,
  3. parses JSON,
  4. enforces "description preserves source" and source-hash matching,
  5. validates via schemas/strategy_spec.schema.json + ambiguities.schema.json.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from engine.validation import SchemaError, validate, validate_spec_extra

from .call_log import LLMCallLogger
from .client import LLMClient


_PROMPT_PATH = Path(__file__).parent / "prompts" / "formalise.md"


def _load_prompt() -> str:
    with open(_PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read()


def formalise(
    text: str,
    client: LLMClient,
    logger: LLMCallLogger,
    *,
    strategy_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (spec, ambiguities) after validation. Raises on any failure."""
    system = _load_prompt()
    user = (
        "Formalise the following informal trading strategy description. "
        "Return JSON with top-level keys `spec` and `ambiguities` as specified.\n\n"
        f"---\n{text}\n---\n"
    )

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
                stage="s03_formalise", strategy_id=strategy_id,
                provider=client.provider, model=client.model,
                system=system, user=user, response=raw,
                response_valid_json=False, response_valid_schema=False,
                latency_ms=latency_ms,
            )
            raise ValueError(f"LLM did not return valid JSON: {e}") from e

        if "spec" not in parsed or "ambiguities" not in parsed:
            raise ValueError("LLM response missing 'spec' or 'ambiguities' keys")

        spec = parsed["spec"]
        ambiguities = parsed["ambiguities"]

        # Enforce hard invariants that LLM output cannot be trusted to honour.
        spec["schema_version"] = "1.0.0"
        spec["description"] = text
        ambiguities["schema_version"] = "1.0.0"
        want_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        ambiguities["source_text_sha256"] = want_hash

        # Schema validation (fail loudly).
        validate(spec, "strategy_spec")
        validate_spec_extra(spec)
        validate(ambiguities, "ambiguities")
        if len(ambiguities["ambiguities"]) < 3:
            raise SchemaError(f"need >=3 ambiguities; got {len(ambiguities['ambiguities'])}")
        missing = [a["id"] for a in ambiguities["ambiguities"]
                   if (a["quote"].rstrip(".") not in text and a["quote"] not in text)]
        if missing:
            raise SchemaError(f"ambiguity quotes not substrings of source: {missing}")
        valid_schema = True
    finally:
        logger.record(
            stage="s03_formalise", strategy_id=strategy_id,
            provider=client.provider, model=client.model,
            system=system, user=user, response=raw,
            response_valid_json=valid_json, response_valid_schema=valid_schema,
            latency_ms=latency_ms,
        )

    return spec, ambiguities
