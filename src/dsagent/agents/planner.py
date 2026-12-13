"""Planner agent building validated StagePlans from SKILL.md procedures + CBR memory."""

from __future__ import annotations

from typing import Any

from dsagent.agents.base import Agent, AgentContext
from dsagent.schemas import MsgType, PlanStep, StagePlan, StageResult
from dsagent.skills.loader import SkillDoc


class PlanValidationError(ValueError):
    """Raised when a StagePlan violates skill allowed tools, outputs, or pre-registered invariants."""


def validate_plan(plan: StagePlan, doc: SkillDoc, config_sha256: str) -> None:
    allowed = set(doc.spec.allowed_tools)
    for step in plan.steps:
        if step.tool not in allowed:
            raise PlanValidationError(
                f"Plan step tool '{step.tool}' not allowed by skill '{doc.spec.name}' ({sorted(allowed)})"
            )
        if "override_primary_metric" in step.params or "override_seed" in step.params:
            raise PlanValidationError("Plan attempted to mutate pre-registered experiment config fields.")
    if not plan.steps:
        raise PlanValidationError(f"Plan for stage '{plan.stage}' has no steps.")
    declared_outputs = {o.name for o in doc.spec.outputs}
    if declared_outputs and not set(plan.expected_outputs).issuperset(declared_outputs):
        missing = sorted(declared_outputs - set(plan.expected_outputs))
        raise PlanValidationError(f"Plan for '{plan.stage}' missing declared outputs: {missing}")


STAGE_PLAN_BLUEPRINTS: dict[str, list[tuple[str, str]]] = {
    "S01_acquire_audit": [
        ("data.load", "Load committed UCI Adult raw files, verify SHA-256 checksums, apply stateless allowlist, dedupe"),
        ("data.profile", "Profile schema, missingness, duplicate count, and class balance"),
    ],
    "S02_split_seal": [
        ("split.make", "Create stratified 80/20 split with pre-registered seed and check zero row-hash overlap"),
        ("vault.seal", "Seal hold-out rows into HoldoutVault and expose TrainView only downstream"),
    ],
    "S03_eda": [
        ("eda.summary", "Compute TrainView summary statistics, missingness, and education 1:1 redundancy"),
        ("eda.mutual_info", "Compute seeded train-only mutual information ranking"),
        ("plots.eda", "Render all 9 publication-quality EDA matplotlib figures strictly on TrainView"),
    ],
    "S04_feature_pipeline": [
        ("features.build_preprocessor", "Construct linear & tree ColumnTransformer pipelines dropping education and fnlwgt"),
        ("features.single_feature_screen", "Run in-fold univariate ROC-AUC leakage screen across retained features"),
    ],
    "S05_baselines": [
        ("models.train_baselines", "Evaluate Dummy (prior, stratified) and default LogisticRegression via outer CV"),
    ],
    "S06_tuning": [
        ("tuning.optuna_search", "Run bounded seeded Optuna TPE tuning on inner CV folds strictly on TrainView"),
    ],
    "S07_oof_eval": [
        ("eval.cv_oof", "Run outer stratified CV for all baselines and tuned models across all 9 metrics"),
        ("eval.select_model", "Select winning model using pre-registered 1-SE parsimony rule"),
        ("calib.compare", "Compare none/sigmoid/isotonic calibration via nested OOF Brier score"),
        ("threshold.from_oof", "Derive OOF-only decision threshold maximizing F1 and hash OOF probabilities"),
        ("eval.error_analysis", "Compute OOF confusion matrix and TP/TN/FP/FN error feature profile"),
        ("eval.perm_importance", "Compute validation-fold permutation importance and plots"),
        ("fairness.slice_metrics", "Compute subgroup TPR/FPR/AUC slices on OOF with min_slice_n suppression"),
        ("fairness.ablation", "Run diagnostic OOF ablation excluding sex and race"),
    ],
    "S08_pre_unseal_audit": [
        ("audit.static_scan", "Run AST static leakage scan across src/dsagent"),
        ("audit.run_invariants", "Verify zero vault reads, zero audit hook violations, and config hash pinning"),
        ("controls.shuffled_label", "Run 3-seed shuffled-label negative control confirming AUC in [0.45, 0.55]"),
        ("controls.permutation_test", "Run LR permutation_test_score confirming real signal p < 0.05"),
        ("audit.fit_fingerprint", "Fit final estimator on TrainView and verify exact X_train preprocessing fingerprint"),
        ("precommit.write", "Serialize final_pipeline.joblib and write cryptographic precommit.json"),
    ],
    "S09_holdout_unseal": [
        ("vault.unseal", "Verify precommit hash and unseal HoldoutVault once with HoldoutAccessToken"),
        ("eval.score_frozen", "Score frozen pipeline at OOF threshold without refitting and render hold-out curves"),
        ("fairness.slice_metrics", "Compute hold-out subgroup slices from the single in-memory read"),
        ("cert.issue", "Issue HoldoutCertificate recording CV-vs-test gap and ledger count"),
    ],
    "S10_report": [
        ("report.render", "Render 18-section final_report.md strictly from verified artifact files"),
    ],
    "S11_final_audit": [
        ("verify.artifacts", "Run end-to-end cryptographic & protocol verification over all artifacts"),
    ],
}


class Planner(Agent):
    """Builds validated StagePlans from active skill L2/L3 docs and CBR memory hits."""

    def __init__(self) -> None:
        super().__init__(name="Planner", bound_skills=("experiment-memory-cbr",))

    def build_plan(
        self,
        ctx: AgentContext,
        *,
        stage: str,
        skill_doc: SkillDoc,
        attempt: int = 0,
        revision: dict[str, Any] | None = None,
    ) -> tuple[StagePlan, list[str]]:
        # Progressive disclosure L2 activation
        sections = skill_doc.load_l2()
        objective = sections.get("Purpose", skill_doc.spec.description).splitlines()[0].strip()

        dataset_meta = ctx.shared.get("dataset_meta", {})
        task_sig = f"binary_classification_tabular_{ctx.config.dataset}"

        ctx.bus.emit(
            sender=self.name,
            recipient="ExperimentMemory",
            msg_type=MsgType.MEMORY_QUERY,
            stage=stage,
            payload={"stage": stage, "task_signature": task_sig, "top_k": 3},
            skill_refs=[ctx.registry.get_l1("experiment-memory-cbr").to_ref(), skill_doc.to_ref()],
        )

        def _retrieve() -> list[Any]:
            return ctx.memory.retrieve(
                stage=stage,
                task_signature=task_sig,
                context=objective,
                dataset_meta=dataset_meta,
                top_k=3,
            )

        hits = self.call_tool(ctx, "memory.retrieve", _retrieve, active_skill="experiment-memory-cbr", stage=stage)

        # Verify G_MEMORY_NO_TEST_LEAK on BOTH raw pre-sanitized retrieved cases AND sanitized output
        leaked_keys: list[str] = list(getattr(ctx.memory, "last_raw_leaks", []))
        hit_summaries: list[dict[str, Any]] = []
        for case, score in hits:
            for k in case.outcome:
                if k.startswith("holdout_"):
                    leaked_keys.append(f"{case.case_id}:{k}")
            hit_summaries.append(
                {
                    "case_id": case.case_id,
                    "source": case.source,
                    "score": score,
                    "lesson": case.lesson,
                }
            )
        ctx.shared.setdefault("memory_hits_by_stage", {})[stage] = hit_summaries
        ctx.shared["leaked_holdout_fields"] = leaked_keys

        ctx.bus.emit(
            sender="ExperimentMemory",
            recipient=self.name,
            msg_type=MsgType.MEMORY_HIT,
            stage=stage,
            payload={"hits": hit_summaries, "leaked_holdout_fields": leaked_keys},
            skill_refs=[ctx.registry.get_l1("experiment-memory-cbr").to_ref()],
        )

        # Progressive disclosure L3: load references on retry or when skill declares references
        loaded_ref_name: str | None = None
        if skill_doc.spec.references and (attempt > 0 or stage in ("S04_feature_pipeline", "S06_tuning", "S10_report")):
            loaded_ref_name = skill_doc.spec.references[0]
            skill_doc.load_l3(loaded_ref_name)

        rev = dict(revision or {})
        blueprint = STAGE_PLAN_BLUEPRINTS[stage]
        steps = [
            PlanStep(
                tool=tool_name,
                params=rev,
                rationale=rationale,
                skill=skill_doc.spec.name,
                needs_reference=loaded_ref_name,
            )
            for tool_name, rationale in blueprint
        ]
        # Optional narrative polish via LLMBackend (NullBackend by default)
        cases_txt = "\n".join(f"- {h['case_id']}: {h['lesson']}" for h in hit_summaries)
        _ = ctx.llm.narrate_plan(stage, objective, cases_txt)

        plan = StagePlan(
            stage=stage,
            objective=objective,
            steps=steps,
            success_gates=[g.id for g in skill_doc.spec.gates],
            retrieved_cases=[h["case_id"] for h in hit_summaries],
            attempt=attempt,
            expected_outputs=[o.name for o in skill_doc.spec.outputs],
        )
        validate_plan(plan, skill_doc, ctx.run_state.config_sha256)

        ctx.bus.emit(
            sender=self.name,
            recipient=skill_doc.spec.agent,
            msg_type=MsgType.PLAN,
            stage=stage,
            payload=plan.model_dump(mode="json"),
            skill_refs=[skill_doc.to_ref(), ctx.registry.get_l1("experiment-memory-cbr").to_ref()],
        )
        return plan, leaked_keys

    def execute(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        return StageResult(stage=plan.stage, status="ok")
