"""Orchestration layer. No math, no direct LLM reasoning.

Responsibilities:
  - State machine (12 stages)
  - Artifact path resolution
  - Config loading
  - Linear stage runner
  - CLI (python -m pipeline ...)
"""
