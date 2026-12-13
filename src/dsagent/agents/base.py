"""Base Agent abstraction with strict SKILL.md tool gating and shared AgentContext."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from dsagent.bus import MessageBus
from dsagent.config import ExperimentConfig
from dsagent.determinism import sha256_file
from dsagent.llm.backend import LLMBackend, NullBackend
from dsagent.memory.case_bank import ExperimentMemory
from dsagent.schemas import ArtifactRef, RunState, SkillRef, StagePlan, StageResult
from dsagent.skills.registry import SkillRegistry


class ToolNotPermitted(PermissionError):
    """Raised when an agent attempts to call a tool not allowed by its bound local skills."""


@dataclass
class AgentContext:
    project_root: Path
    config: ExperimentConfig
    config_path: Path
    artifacts_dir: Path
    reports_dir: Path
    registry: SkillRegistry
    bus: MessageBus
    memory: ExperimentMemory
    run_state: RunState
    llm: LLMBackend = field(default_factory=NullBackend)
    shared: dict[str, Any] = field(default_factory=dict)

    def register_artifact(self, path: Path, kind: str) -> ArtifactRef:
        return ArtifactRef(
            path=str(path.relative_to(self.project_root)).replace("\\", "/")
            if path.is_relative_to(self.project_root)
            else str(path),
            sha256=sha256_file(path),
            kind=kind,  # type: ignore[arg-type]
        )


class Agent(ABC):
    """Base specialist agent bound strictly to local SKILL.md specifications."""

    name: str
    bound_skills: tuple[str, ...]

    def __init__(self, name: str, bound_skills: list[str] | tuple[str, ...]) -> None:
        self.name = name
        self.bound_skills = tuple(bound_skills)

    def skill_refs(self, registry: SkillRegistry) -> list[SkillRef]:
        return [registry.get_l1(s).to_ref() for s in self.bound_skills]

    def allowed_tools(self, registry: SkillRegistry, active_skill: str | None = None) -> set[str]:
        if active_skill is not None:
            if active_skill not in self.bound_skills:
                raise ToolNotPermitted(
                    f"Agent '{self.name}' is not bound to skill '{active_skill}' "
                    f"(bound: {self.bound_skills})."
                )
            skills = [active_skill]
        else:
            skills = list(self.bound_skills)
        tools: set[str] = set()
        for s in skills:
            tools.update(registry.get_l1(s).spec.allowed_tools)
        return tools

    def call_tool(
        self,
        ctx: AgentContext,
        tool_name: str,
        fn: Callable[..., Any],
        *args: Any,
        active_skill: str | None = None,
        stage: str = "",
        **kwargs: Any,
    ) -> Any:
        permitted = self.allowed_tools(ctx.registry, active_skill=active_skill)
        if tool_name not in permitted:
            raise ToolNotPermitted(
                f"Agent '{self.name}' attempted disallowed tool '{tool_name}'. "
                f"Allowed by bound skills {self.bound_skills}: {sorted(permitted)}"
            )
        ctx.run_state.tool_calls.append(
            {
                "step": ctx.bus.clock.current,
                "stage": stage,
                "agent": self.name,
                "tool": tool_name,
            }
        )
        return fn(*args, **kwargs)

    @abstractmethod
    def execute(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        ...
