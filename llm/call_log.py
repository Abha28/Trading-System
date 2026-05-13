"""Append-only audit log for every LLM call.

Persisted to `artifacts/llm_calls.json`. Raw system/user/response are also
dumped to `artifacts/llm_raw/<ts>_<hash>.json` for post-hoc inspection.

The log stores SHA-256 hashes of inputs/outputs so diffs are auditable and
evaluators can verify every LLM call without reading raw text.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any


LOG_FILENAME = "llm_calls.json"
RAW_DIR = "llm_raw"
SCHEMA_VERSION = "1.0.0"


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class LLMCallLogger:
    """Simple append-only logger. Writes the full log on every append.

    Rewriting is cheap (few entries), and keeps the on-disk file a single
    valid JSON document that any tool can parse.
    """

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.log_path = self.artifacts_dir / LOG_FILENAME
        self.raw_dir = self.artifacts_dir / RAW_DIR
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            self._write([])

    def _read(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        with open(self.log_path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        return list(doc.get("calls", []))

    def _write(self, calls: list[dict[str, Any]]) -> None:
        doc = {"schema_version": SCHEMA_VERSION, "calls": calls}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, sort_keys=True, indent=2)
            f.write("\n")

    def record(
        self,
        *,
        stage: str,
        strategy_id: str | None,
        provider: str,
        model: str,
        system: str,
        user: str,
        response: str,
        response_valid_json: bool,
        response_valid_schema: bool,
        latency_ms: float | None = None,
        attempt: int = 1,
    ) -> dict[str, Any]:
        ts = _now_iso()
        sys_h = _sha256(system)
        usr_h = _sha256(user)
        rsp_h = _sha256(response)
        raw_name = f"{ts.replace(':', '').replace('-', '')}_{rsp_h[:12]}.json"
        raw_path = self.raw_dir / raw_name
        raw_payload = {"system": system, "user": user, "response": response, "stage": stage,
                       "strategy_id": strategy_id, "provider": provider, "model": model}
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(raw_payload, f, ensure_ascii=False, sort_keys=True, indent=2)
        entry = {
            "ts": ts,
            "stage": stage,
            "strategy_id": strategy_id,
            "provider": provider,
            "model": model,
            "system_sha256": sys_h,
            "user_sha256": usr_h,
            "response_sha256": rsp_h,
            "response_valid_json": bool(response_valid_json),
            "response_valid_schema": bool(response_valid_schema),
            "latency_ms": float(latency_ms) if latency_ms is not None else None,
            "raw_path": str(raw_path.relative_to(self.artifacts_dir)).replace("\\", "/"),
            "attempt": int(attempt),
        }
        calls = self._read()
        calls.append(entry)
        self._write(calls)
        return entry
