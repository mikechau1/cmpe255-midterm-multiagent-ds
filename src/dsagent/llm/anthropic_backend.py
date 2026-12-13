"""Optional Anthropic Claude narrative backend (lazy import; never alters decisions or metrics)."""

from __future__ import annotations

import os


class AnthropicNarrativeBackend:
    """Optional narrative-only LLM adapter using Claude Opus 5.5 via lazy anthropic SDK import."""

    name = "anthropic"

    def __init__(self, model: str = "claude-opus-5-5") -> None:
        self.model = model
        self._api_key = os.environ.get("ANTHROPIC_API_KEY", "")

    def _call(self, system_prompt: str, user_prompt: str, fallback: str) -> str:
        if not self._api_key:
            return fallback
        try:
            import anthropic  # type: ignore[import-not-found]

            client = anthropic.Anthropic(api_key=self._api_key)
            resp = client.messages.create(
                model=self.model,
                max_tokens=200,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return resp.content[0].text.strip()
        except Exception:
            return fallback

    def narrate_plan(self, stage: str, objective: str, cases_summary: str) -> str:
        fallback = f"Skill-governed plan for {stage}: {objective}"
        return self._call(
            "Summarize the data science stage plan concisely in 1-2 sentences without changing parameters.",
            f"Stage: {stage}\nObjective: {objective}\nRetrieved CBR lessons:\n{cases_summary}",
            fallback,
        )

    def narrate_reflection(self, stage: str, diagnosis: str, lessons: list[str]) -> str:
        return self._call(
            "Summarize the stage reflection diagnosis concisely in 1-2 sentences.",
            f"Stage: {stage}\nDiagnosis: {diagnosis}\nLessons: {lessons}",
            diagnosis,
        )
