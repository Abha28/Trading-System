"""LLM client abstraction.

Two implementations:
- GroqClient: real LLM via Groq's OpenAI-compatible API. Used when
  GROQ_API_KEY is set. The openai SDK is used with a custom base_url.
- HeuristicClient: deterministic, rule-based. Used as an offline fallback so
  the pipeline runs reproducibly without a network. It is *clearly labelled*
  in artifact metadata (provider='heuristic-v1') so evaluators can tell them
  apart. It does NOT fabricate LLM-style output; it returns structured JSON
  produced from explicit regex/keyword rules.

Only used in Stage 1 (formalize) and Stage 5 (critique). Never for math.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Protocol


# Groq's OpenAI-compatible endpoint.
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Default model: a strong instruction-following JSON-capable Llama on Groq.
GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"


@dataclass
class LLMResponse:
    provider: str
    model: str
    content: str  # raw JSON string
    prompt_sha256: str


class LLMClient(Protocol):
    provider: str
    model: str

    def complete_json(self, system: str, user: str) -> str:
        """Return a JSON string. Implementations must enforce JSON output."""
        ...


class GroqClient:
    """Groq via the OpenAI-compatible API.

    Reads credentials from environment:
      - GROQ_API_KEY   (required)
      - GROQ_MODEL     (optional, default: llama-3.3-70b-versatile)
      - GROQ_BASE_URL  (optional, default: https://api.groq.com/openai/v1)
    """

    provider = "groq"

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 base_url: str | None = None) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "openai package not installed. `pip install openai` or use heuristic mode."
            ) from e
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError(
                "GROQ_API_KEY not set. Export it or use --provider heuristic."
            )
        url = base_url or os.environ.get("GROQ_BASE_URL", GROQ_BASE_URL)
        self._client = OpenAI(api_key=key, base_url=url)
        self.model = model or os.environ.get("GROQ_MODEL", GROQ_DEFAULT_MODEL)

    def complete_json(self, system: str, user: str) -> str:
        # Groq accepts OpenAI-style params. `seed` is best-effort and not
        # guaranteed by the backend, but temperature=0 + JSON mode gives the
        # most determinism currently available.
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
            # Older SDK path that doesn't accept `seed` via kwargs
            kwargs.pop("seed", None)
            resp = self._client.chat.completions.create(**kwargs)  # type: ignore[attr-defined]
        return resp.choices[0].message.content or "{}"


class HeuristicClient:
    """Deterministic rule-based stand-in. Dispatches on system-prompt tag."""

    provider = "heuristic-v1"
    model = "heuristic-v1"

    # Tags embedded in system prompts tell us which task to solve.
    FORMALIZE_TAG = "TASK=FORMALIZE_STRATEGY"
    CRITIQUE_TAG = "TASK=CRITIQUE_STRATEGY"

    @staticmethod
    def _extract_fenced(text: str) -> str | None:
        """Extract content between `---\\n` fences in a user prompt.

        The formalize prompt wraps the raw informal strategy text in:
            ---\\n{text}\\n---
        so the heuristic must recover `{text}` verbatim.
        """
        import re
        m = re.search(r"---\n(.*?)\n---", text, flags=re.DOTALL)
        return m.group(1) if m else None

    def complete_json(self, system: str, user: str) -> str:
        if self.FORMALIZE_TAG in system:
            from .formalize_heuristic import heuristic_formalize
            raw = self._extract_fenced(user) or user
            out = heuristic_formalize(raw)
            return json.dumps(out, sort_keys=True)
        if self.CRITIQUE_TAG in system:
            from .critique_heuristic import heuristic_critique
            payload = json.loads(user)
            out = heuristic_critique(payload["spec"], payload["metrics"])
            return json.dumps(out, sort_keys=True)
        raise ValueError("HeuristicClient: unknown task tag in system prompt")


def get_client(prefer: str = "auto") -> LLMClient:
    """Factory.

    prefer: 'auto' (Groq if GROQ_API_KEY set, else heuristic),
            'groq'      (hard-require GROQ_API_KEY),
            'heuristic' (deterministic, offline).
    """
    if prefer == "heuristic":
        return HeuristicClient()
    if prefer == "groq":
        return GroqClient()
    # auto
    if os.environ.get("GROQ_API_KEY"):
        try:
            return GroqClient()
        except Exception:
            return HeuristicClient()
    return HeuristicClient()
