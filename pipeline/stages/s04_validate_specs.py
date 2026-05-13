"""Stage 4 — SPECS_VALIDATED.

Revalidates every spec + ambiguities file against schemas and extra rules.
Fails loudly on the first bad spec. Stage 3 already validates; this stage
is the evaluator-facing re-check.
"""
from __future__ import annotations

import hashlib
from typing import Any

from engine.io import read_json
from engine.validation import SchemaError, validate, validate_spec_extra

from ..paths import Paths


def run(paths: Paths) -> dict[str, Any]:
    strategies = read_json(paths.strategies_json)["strategies"]
    errors: list[str] = []
    for entry in strategies:
        sid = entry["id"]
        text = entry["text"]
        try:
            spec = read_json(paths.spec(sid))
            amb = read_json(paths.ambiguities(sid))
            validate(spec, "strategy_spec")
            validate_spec_extra(spec)
            validate(amb, "ambiguities")
            if spec["description"] != text:
                raise SchemaError(f"{sid}: spec.description does not equal source text verbatim")
            want = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if amb["source_text_sha256"] != want:
                raise SchemaError(f"{sid}: ambiguities.source_text_sha256 mismatch")
            if len(amb["ambiguities"]) < 3:
                raise SchemaError(f"{sid}: <3 ambiguities")
            missing = [a["id"] for a in amb["ambiguities"]
                       if (a["quote"].rstrip(".") not in text and a["quote"] not in text)]
            if missing:
                raise SchemaError(f"{sid}: quotes not in source: {missing}")
        except Exception as e:
            errors.append(f"{sid}: {e}")

    if errors:
        raise SchemaError("spec validation failed: " + "; ".join(errors))
    return {"n_validated": len(strategies)}
