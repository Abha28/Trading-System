"""Stage 5: critique. LLM reasons over spec + metrics but NEVER modifies metrics.

Output schema is validated; malformed output fails loudly.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema

from .io_utils import read_json, sha256_file, write_json
from .llm import LLMClient


CRITIQUE_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["critique_version", "summary", "findings", "recommendations"],
    "additionalProperties": True,
    "properties": {
        "critique_version": {"type": "string"},
        "summary": {"type": "string"},
        "findings": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["severity", "category", "finding", "implication", "suggested_action"],
                "properties": {
                    "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                    "category": {"type": "string"},
                    "finding": {"type": "string"},
                    "implication": {"type": "string"},
                    "suggested_action": {"type": "string"},
                },
            },
        },
        "recommendations": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string"},
        },
    },
}


CRITIQUE_SYSTEM = """TASK=CRITIQUE_STRATEGY

You are a quantitative researcher reviewing a formalised trading strategy
and its deterministic backtest metrics. You DO NOT recompute metrics. You
interpret structure and thresholds only.

Return a single JSON object with keys:
- critique_version: short string (e.g. "llm-v1")
- summary: one paragraph
- findings: array (>=1) of {severity (low|medium|high), category, finding,
  implication, suggested_action}
- recommendations: array (>=1) of strings.

Required review axes: statistical significance (trade count), risk-adjusted
return (Sharpe/Sortino), drawdown tolerance, overfitting/parameter count,
transaction cost sensitivity, regime dependence, execution/lookahead
assumptions.

Be concrete and reference the metric values you were given. Never invent
values not present in the input."""


def critique(spec: dict[str, Any], metrics: dict[str, Any], client: LLMClient, out_dir: Path) -> dict[str, Any]:
    user_payload = {"spec": spec, "metrics": metrics}
    user = json.dumps(user_payload, sort_keys=True)

    raw = client.complete_json(CRITIQUE_SYSTEM, user)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Critique: invalid JSON: {e}") from e

    try:
        jsonschema.validate(parsed, CRITIQUE_SCHEMA)
    except jsonschema.ValidationError as e:
        raise ValueError(f"Critique failed schema: {e.message}") from e

    critique_path = out_dir / "critique.json"
    write_json(critique_path, parsed)
    manifest = {
        "stage": "critique",
        "stage_version": 1,
        "provider": client.provider,
        "model": client.model,
        "critique_sha256": sha256_file(critique_path),
        "n_findings": len(parsed["findings"]),
    }
    write_json(out_dir / "stage5_manifest.json", manifest)
    return manifest


def stage_critique(out_dir: Path, client: LLMClient) -> dict[str, Any]:
    spec = read_json(out_dir / "spec.json")
    metrics = read_json(out_dir / "metrics.json")
    return critique(spec, metrics, client, out_dir)
