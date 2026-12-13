"""Supervisor agent routing stage tasks to specialists (business-science pattern)."""

from __future__ import annotations

from dsagent.agents.base import Agent, AgentContext
from dsagent.schemas import Message, MsgType, StagePlan, StageResult


class Supervisor(Agent):
    """Routes each stage task to its designated specialist under ds-orchestration skill."""

    def __init__(self) -> None:
        super().__init__(name="Supervisor", bound_skills=("ds-orchestration",))

    def route_stage(
        self,
        ctx: AgentContext,
        *,
        stage: str,
        specialist_name: str,
        skill_name: str,
        attempt: int,
    ) -> Message:
        def _route() -> Message:
            return ctx.bus.emit(
                sender=self.name,
                recipient=specialist_name,
                msg_type=MsgType.TASK,
                stage=stage,
                payload={
                    "specialist": specialist_name,
                    "skill": skill_name,
                    "attempt": attempt,
                    "config_sha256": ctx.run_state.config_sha256,
                },
                skill_refs=self.skill_refs(ctx.registry),
            )

        return self.call_tool(ctx, "route", _route, active_skill="ds-orchestration", stage=stage)

    def execute(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        return StageResult(stage=plan.stage, status="ok")
