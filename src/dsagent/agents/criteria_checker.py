"""CriteriaChecker (Reviewer) running declared skill gates and verifying output contracts."""

from __future__ import annotations

from pathlib import Path

from dsagent.agents.base import Agent, AgentContext
from dsagent.schemas import GateResult, ReviewReport, StagePlan, StageResult
from dsagent.skills.gates import GateContext, run_gate
from dsagent.skills.loader import SkillDoc


class CriteriaChecker(Agent):
    """Evaluates every gate declared in the active SKILL.md and checks declared output paths."""

    def __init__(self) -> None:
        super().__init__(name="CriteriaChecker", bound_skills=("ds-orchestration",))

    def review(
        self,
        ctx: AgentContext,
        *,
        stage: str,
        skill_doc: SkillDoc,
        result: StageResult,
    ) -> ReviewReport:
        def _run_gates() -> ReviewReport:
            gctx = GateContext(
                stage=stage,
                run_state=ctx.run_state,
                config_path=ctx.config_path,
                project_root=ctx.project_root,
                artifacts_dir=ctx.artifacts_dir,
                reports_dir=ctx.reports_dir,
                stage_data=result.data,
                shared=ctx.shared,
            )
            gate_results: list[GateResult] = []
            for gspec in skill_doc.spec.gates:
                if stage == "S11_final_audit" and gspec.id == "G_NO_VAULT_ACCESS_YET":
                    from dsagent.schemas import SkillGateSpec

                    gr = run_gate(SkillGateSpec(id="G_VAULT_SINGLE_READ", severity="BLOCK"), gctx)
                else:
                    gr = run_gate(gspec, gctx)
                gate_results.append(gr)
                if not gr.passed and gr.severity == "WARN":
                    msg = f"[{stage}] {gr.gate_id} WARN: {gr.message}"
                    if msg not in ctx.run_state.warnings:
                        ctx.run_state.warnings.append(msg)

            # Verify outputs declared in SKILL.md (mapped to active artifacts_dir / reports_dir)
            missing_outputs: list[str] = []
            for out_spec in skill_doc.spec.outputs:
                # Skip outputs owned by a sibling stage sharing a multi-stage skill (e.g. S05 vs S06)
                if stage == "S05_baselines" and out_spec.name in ("tuning_trials", "best_params"):
                    continue
                if stage == "S06_tuning" and out_spec.name == "baselines_oof":
                    continue
                if stage == "S11_final_audit":
                    continue
                resolved = self._resolve_output_path(ctx, out_spec.path)
                if not resolved.exists():
                    missing_outputs.append(f"{out_spec.name}:{resolved}")

            return ReviewReport(
                stage=stage,
                gates=gate_results,
                outputs_ok=len(missing_outputs) == 0 and result.status == "ok",
                missing_outputs=missing_outputs,
            )

        return self.call_tool(
            ctx,
            "gates.run",
            _run_gates,
            active_skill="ds-orchestration",
            stage=stage,
        )

    @staticmethod
    def _resolve_output_path(ctx: AgentContext, declared: str) -> Path:
        if declared.startswith("artifacts/"):
            return ctx.artifacts_dir / declared[len("artifacts/") :]
        if declared.startswith("reports/"):
            return ctx.reports_dir / declared[len("reports/") :]
        return ctx.project_root / declared

    def execute(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        return StageResult(stage=plan.stage, status="ok")
