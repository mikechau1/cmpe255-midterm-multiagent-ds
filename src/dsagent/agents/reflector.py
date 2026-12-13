"""StageReflector turning execution, review, and audit feedback into CBR lessons and transitions."""

from __future__ import annotations

from typing import Any

from dsagent.agents.base import Agent, AgentContext
from dsagent.schemas import (
    AuditReport,
    Case,
    Reflection,
    ReviewReport,
    StagePlan,
    StageResult,
)
from dsagent.skills.loader import SkillDoc


class StageReflector(Agent):
    """Implements K-Dense StageReflector + DS-Agent CBR lesson writer."""

    def __init__(self) -> None:
        super().__init__(
            name="StageReflector",
            bound_skills=("stage-reflection", "experiment-memory-cbr"),
        )

    def reflect(
        self,
        ctx: AgentContext,
        *,
        stage: str,
        skill_doc: SkillDoc,
        attempt: int,
        result: StageResult,
        review: ReviewReport,
        audit: AuditReport,
    ) -> Reflection:
        failed_review = [g for g in review.gates if not g.passed and g.severity == "BLOCK"]
        failed_audit = [c for c in audit.checks if not c.passed and c.severity == "BLOCK"]
        warn_gates = [g for g in review.gates if not g.passed and g.severity == "WARN"]

        lessons: list[str] = []
        revision: dict[str, Any] | None = None

        if review.passed and audit.verdict == "PASS":
            diagnosis = f"Stage {stage} passed all BLOCK gates and anti-reward-hacking invariants."
            if warn_gates:
                diagnosis += f" Recorded {len(warn_gates)} WARN notice(s)."
            if stage in ("S09_holdout_unseal", "S10_report", "S11_final_audit"):
                # Quarantine hold-out numbers from CBR lesson text (G_MEMORY_NO_TEST_LEAK)
                lessons.append(
                    f"Stage {stage} completed under precommitment and single-read protocol; hold-out metrics quarantined from CBR."
                )
            else:
                note = result.notes[0] if result.notes else diagnosis
                lessons.append(note)
            next_action = "PROCEED"
        elif failed_audit:
            ids = [c.gate_id for c in failed_audit]
            diagnosis = f"AntiRewardHackingAuditor vetoed stage {stage}: failed {ids}."
            lessons.append(f"Halted on audit failure {ids} to protect evaluation integrity.")
            next_action = "HALT"
        elif attempt < skill_doc.spec.max_retries and stage not in (
            "S02_split_seal",
            "S08_pre_unseal_audit",
            "S09_holdout_unseal",
        ):
            failed_ids = [g.gate_id for g in failed_review]
            diagnosis = (
                f"Stage {stage} attempt {attempt} failed BLOCK gate(s) {failed_ids}; "
                f"proposing bounded retry {attempt + 1}/{skill_doc.spec.max_retries}."
            )
            revision = self._propose_revision(stage, failed_review)
            lessons.append(f"Retrying {stage} after {failed_ids} with revision {revision}.")
            next_action = "RETRY_WITH_REVISION"
        else:
            failed_ids = [g.gate_id for g in failed_review]
            diagnosis = (
                f"Stage {stage} exhausted retries or failed non-retryable gates: "
                f"gates={failed_ids}, missing_outputs={review.missing_outputs}."
            )
            lessons.append(diagnosis)
            next_action = "HALT"

        # Write run-sourced CBR lesson (tagging S09+ metrics under holdout_* so retriever strips them)
        def _write_case() -> None:
            outcome: dict[str, Any] = {"status": next_action, "attempt": attempt}
            if stage in ("S09_holdout_unseal", "S10_report", "S11_final_audit"):
                for k, v in result.metrics.items():
                    outcome[f"holdout_{k}"] = v
            else:
                for k, v in result.metrics.items():
                    outcome[k] = v

            case_id = f"run-{ctx.run_state.run_id}-{stage}-a{attempt}"
            case = Case(
                case_id=case_id,
                source="run",
                task_signature=f"binary_classification_tabular_{ctx.config.dataset}",
                dataset_meta=ctx.shared.get("dataset_meta", {}),
                stage=stage,
                context=f"Stage {stage} execution ({ctx.config.profile} profile)",
                action={"revision": revision} if revision else {"stage": stage},
                outcome=outcome,
                lesson=lessons[0] if lessons else diagnosis,
            )
            ctx.memory.add_case(case)

        self.call_tool(
            ctx,
            "memory.write",
            _write_case,
            active_skill="stage-reflection",
            stage=stage,
        )

        narrated = ctx.llm.narrate_reflection(stage, diagnosis, lessons)
        return Reflection(
            stage=stage,
            attempt=attempt,
            diagnosis=narrated,
            lessons=lessons,
            next_action=next_action,  # type: ignore[arg-type]
            revision=revision,
        )

    @staticmethod
    def _propose_revision(stage: str, failed_gates: list[Any]) -> dict[str, Any]:
        for g in failed_gates:
            if g.gate_id == "G_SINGLE_FEATURE_AUC":
                flagged = list(g.evidence.get("flagged_block", {}).keys())
                if flagged:
                    return {"extra_drop_features": flagged}
            if g.gate_id == "G_BUDGET_RESPECTED":
                return {"compact_search_space": True}
        return {"retry_stage": stage}

    def execute(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        return StageResult(stage=plan.stage, status="ok")
