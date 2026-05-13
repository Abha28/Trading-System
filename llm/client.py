"""LLM client abstraction.

- GroqClient: real LLM via Groq's OpenAI-compatible API.
- HeuristicClient: deterministic rule-based stand-in (offline fallback).
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol


GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"


class LLMClient(Protocol):
    provider: str
    model: str

    def complete_json(self, system: str, user: str) -> str: ...


class GroqClient:
    """Groq via the OpenAI-compatible API.

    Reads from environment:
      GROQ_API_KEY     required
      GROQ_MODEL       default: llama-3.3-70b-versatile
      GROQ_BASE_URL    default: https://api.groq.com/openai/v1
    """

    provider = "groq"

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 base_url: str | None = None) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("openai package not installed.") from e
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError(
                "GROQ_API_KEY not set. Export it or use --provider heuristic."
            )
        url = base_url or os.environ.get("GROQ_BASE_URL", GROQ_BASE_URL)
        self._client = OpenAI(api_key=key, base_url=url)
        self.model = model or os.environ.get("GROQ_MODEL", GROQ_DEFAULT_MODEL)

    def complete_json(self, system: str, user: str) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        try:
            kwargs["seed"] = 0
            resp = self._client.chat.completions.create(**kwargs)  # type: ignore[attr-defined]
        except TypeError:
            kwargs.pop("seed", None)
            resp = self._client.chat.completions.create(**kwargs)  # type: ignore[attr-defined]
        return resp.choices[0].message.content or "{}"


class HeuristicClient:
    """Deterministic rule-based stand-in. Dispatches on system-prompt tag."""

    provider = "heuristic-v1"
    model = "heuristic-v1"

    FORMALISE_TAG = "TASK=FORMALISE_STRATEGY"
    CRITIQUE_TAG = "TASK=CRITIQUE_STRATEGY"

    @staticmethod
    def _extract_fenced(text: str) -> str | None:
        m = re.search(r"---\n(.*?)\n---", text, flags=re.DOTALL)
        return m.group(1) if m else None

    def complete_json(self, system: str, user: str) -> str:
        if self.FORMALISE_TAG in system:
            from .heuristic import heuristic_formalise
            raw = self._extract_fenced(user) or user
            return json.dumps(heuristic_formalise(raw), sort_keys=True)
        if self.CRITIQUE_TAG in system:
            from .heuristic import heuristic_critique
            payload = json.loads(user)
            return json.dumps(
                heuristic_critique(payload["spec"], payload["metrics"]),
                sort_keys=True,
            )
        raise ValueError("HeuristicClient: unknown task tag in system prompt")


def get_client(prefer: str = "auto") -> LLMClient:
    """prefer: 'auto' | 'groq' | 'heuristic'."""
    if prefer == "heuristic":
        return HeuristicClient()
    if prefer == "groq":
        return GroqClient()
    if os.environ.get("GROQ_API_KEY"):
        try:
            return GroqClient()
        except Exception:
            return HeuristicClient()
    return HeuristicClient()
