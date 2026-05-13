"""Stage 1: formalize informal text into a validated StrategySpec.

LLM output is NEVER trusted: it is parsed as JSON, schema-validated, and
on failure we fail loudly. The LLM only chooses rule types and parameters;
all numerical computation is done downstream in deterministic Python.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import jsonschema

from .io_utils import sha256_bytes, write_json, write_text
from .llm import LLMClient
from .schema import (
    STRATEGY_SCHEMA,
    AMBIGUITY_SCHEMA,
    validate_spec,
    validate_ambiguities,
)


FORMALIZE_SYSTEM = f"""TASK=FORMALIZE_STRATEGY

You convert an informal retail trading strategy description into a strict
JSON object. Do not compute any metrics. Do not backtest. Only extract and
structure. Preserve the user's wording in the `description` field exactly.

Respond with a single JSON object with keys:
- spec: object matching the StrategySpec schema below.
- ambiguities: object with keys source_text_sha256 (string, sha256 of the
  input text) and ambiguities (array of >=3 items, each with id, quote,
  issue, assumption). The `quote` must be an exact substring of the input.

Rules:
- Never invent details not in the text. Instead, list them as ambiguities
  with explicit assumptions.
- At least THREE substantive ambiguities must be listed.
- Only use rule types: sma_crossover, ema_crossover, rsi_threshold,
  price_breakout, stop_loss, take_profit, trailing_stop, time_exit.
- Fast SMA/EMA must be strictly less than slow.
- Dates must be YYYY-MM-DD and start_date < end_date.

StrategySpec JSON schema:
{json.dumps(STRATEGY_SCHEMA, indent=2)}

Ambiguity JSON schema:
{json.dumps(AMBIGUITY_SCHEMA, indent=2)}
"""


def _enforce_source_hash(ambiguities: dict[str, Any], text: str) -> None:
    want = hashlib.sha256(text.encode("utf-8")).hexdigest()
    got = ambiguities.get("source_text_sha256")
    if got != want:
        # Overwrite rather than trust LLM here. This keeps provenance strict.
        ambiguities["source_text_sha256"] = want


def _verify_quotes(ambiguities: dict[str, Any], text: str) -> None:
    missing = []
    for a in ambiguities["ambiguities"]:
        quote = a["quote"]
        # Allow truncation marker '...' from heuristic formatter
        q = quote.rstrip(".")
        if q and q not in text and quote not in text:
            missing.append(a["id"])
    if missing:
        raise ValueError(f"Ambiguity quotes not found verbatim in source: {missing}")


def formalize(text: str, client: LLMClient, out_dir: Path) -> dict[str, Any]:
    """Run Stage 1. Writes spec.json, ambiguities.json, informal.txt.

    Returns a stage manifest dict.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    text_hash = sha256_bytes(text.encode("utf-8"))
    write_text(out_dir / "informal.txt", text)

    user_prompt = (
        "Formalize the following informal trading strategy description. "
        "Return JSON with top-level keys `spec` and `ambiguities` as specified.\n\n"
        f"---\n{text}\n---\n"
    )

    raw = client.complete_json(FORMALIZE_SYSTEM, user_prompt)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM did not return valid JSON: {e}\n---\n{raw[:500]}") from e

    if "spec" not in parsed or "ambiguities" not in parsed:
        raise ValueError("LLM response missing 'spec' or 'ambiguities' keys")

    spec = parsed["spec"]
    ambiguities = parsed["ambiguities"]

    # Ensure description preserves input verbatim. This enforces the
    # "preserve original wording" constraint regardless of LLM behaviour.
    spec["description"] = text

    # Enforce source hash (strict provenance).
    _enforce_source_hash(ambiguities, text)

    # Schema validation (fail loudly).
    try:
        validate_spec(spec)
    except jsonschema.ValidationError as e:
        raise ValueError(f"Spec failed schema validation: {e.message}") from e

    try:
        validate_ambiguities(ambiguities)
    except jsonschema.ValidationError as e:
        raise ValueError(f"Ambiguities failed schema validation: {e.message}") from e

    # Ambiguity minimum count (redundant with schema but explicit).
    if len(ambiguities["ambiguities"]) < 3:
        raise ValueError("At least 3 ambiguities required; got %d" % len(ambiguities["ambiguities"]))

    # Verify quotes are substrings of source text.
    _verify_quotes(ambiguities, text)

    spec_hash = write_json(out_dir / "spec.json", spec)
    amb_hash = write_json(out_dir / "ambiguities.json", ambiguities)

    manifest = {
        "stage": "formalize",
        "stage_version": 1,
        "provider": client.provider,
        "model": client.model,
        "input_text_sha256": text_hash,
        "spec_sha256": spec_hash,
        "ambiguities_sha256": amb_hash,
        "n_ambiguities": len(ambiguities["ambiguities"]),
    }
    write_json(out_dir / "stage1_manifest.json", manifest)
    return manifest
