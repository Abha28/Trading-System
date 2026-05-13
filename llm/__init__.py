"""LLM reasoning layer.

HARD RULE: modules in `llm/` do not perform numerical backtest / metric
computation. They prompt, parse, and schema-validate. All math lives in
`engine/`. Enforced by tests/static/test_layer_boundaries.py.
"""
from .client import GroqClient, HeuristicClient, LLMClient, get_client

__all__ = ["GroqClient", "HeuristicClient", "LLMClient", "get_client"]
