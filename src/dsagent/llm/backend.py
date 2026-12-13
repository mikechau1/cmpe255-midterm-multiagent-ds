"""LLMBackend protocol and deterministic NullBackend (default DSAGENT_LLM=none)."""

from __future__ import annotations

import os
from typing import Protocol


class LLMBackend(Protocol):
    name: str

    def narrate_plan(self, stage: str, objective: str, cases_summary: str) -> str:
        ...

    def narrate_reflection(self, stage: str, diagnosis: str, lessons: list[str]) -> str:
        ...


class NullBackend:
    """Deterministic zero-API-key backend (default)."""

    name = "none"

    def narrate_plan(self, stage: str, objective: str, cases_summary: str) -> str:
        return f"Deterministic skill-governed plan for {stage}: {objective}"

    def narrate_reflection(self, stage: str, diagnosis: str, lessons: list[str]) -> str:
        return diagnosis


def get_llm_backend() -> LLMBackend:
    choice = os.environ.get("DSAGENT_LLM", "none").strip().lower()
    if choice in ("", "none", "null"):
        return NullBackend()
    if choice == "anthropic":
        from dsagent.llm.anthropic_backend import AnthropicNarrativeBackend

        return AnthropicNarrativeBackend()
    raise ValueError(f"Unsupported DSAGENT_LLM backend: {choice}")
