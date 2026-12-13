"""AntiRewardHackingAuditor: independent veto executing invariants, negative controls, and verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from dsagent.agents.base import Agent, AgentContext
from dsagent.audit.leakage_checks import verify_fit_fingerprint
from dsagent.audit.runtime_guards import get_violation_log
from dsagent.audit.static_scan import scan_directory
from dsagent.determinism import sha256_file
from dsagent.ds.calibration import fit_final_estimator
from dsagent.ds.controls import run_lr_permutation_test, run_shuffled_label_control
from dsagent.ds.models import build_model_pipeline
from dsagent.ds.split import TrainView
from dsagent.schemas import (
    AuditReport,
    GateResult,
    Precommit,
    SkillGateSpec,
    StagePlan,
    StageResult,
    Threshold,
)
from dsagent.skills.gates import GateContext, run_gate


class AntiRewardHackingAuditor(Agent):
    """Independent anti-leakage auditor; never receives a HoldoutAccessToken."""

    def __init__(self) -> None:
        super().__init__(
            name="AntiRewardHackingAuditor",
            bound_skills=("anti-reward-hacking-audit",),
        )

    def audit_stage_invariants(self, ctx: AgentContext, stage: str) -> AuditReport:
        """Cross-cutting cheap invariants run after every stage."""
        gctx = GateContext(
            stage=stage,
            run_state=ctx.run_state,
            config_path=ctx.config_path,
            project_root=ctx.project_root,
            artifacts_dir=ctx.artifacts_dir,
            reports_dir=ctx.reports_dir,
            stage_data={"leaked_holdout_fields": ctx.shared.get("leaked_holdout_fields", [])},
            shared=ctx.shared,
        )
        checks: list[GateResult] = [
            run_gate(SkillGateSpec(id="G_STAGE_ORDER", severity="BLOCK"), gctx),
            run_gate(SkillGateSpec(id="G_CONFIG_HASH_PINNED", severity="BLOCK"), gctx),
            run_gate(SkillGateSpec(id="G_MEMORY_NO_TEST_LEAK", severity="BLOCK"), gctx),
        ]
        # Always verify zero unauthorized runtime vault-open violations on EVERY stage
        runtime_v = get_violation_log()
        checks.append(
            GateResult(
                gate_id="G_RUNTIME_GUARD_CLEAN",
                passed=len(runtime_v) == 0,
                severity="BLOCK",
                evidence={"violation_count": len(runtime_v), "violations": runtime_v},
                message="Zero unauthorized vault file-open events"
                if not runtime_v
                else f"Unauthorized vault opens detected: {len(runtime_v)}",
            )
        )
        # Prior to S09, verify zero vault reads
        if stage not in ("S09_holdout_unseal", "S10_report", "S11_final_audit"):
            checks.append(run_gate(SkillGateSpec(id="G_NO_VAULT_ACCESS_YET", severity="BLOCK"), gctx))

        verdict = "PASS" if all(c.passed for c in checks if c.severity == "BLOCK") else "FAIL"
        return AuditReport(stage=stage, checks=checks, verdict=verdict)

    def execute(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        if plan.stage == "S08_pre_unseal_audit":
            return self._run_s08(ctx, plan)
        if plan.stage == "S11_final_audit":
            return self._run_s11(ctx, plan)
        raise ValueError(f"AntiRewardHackingAuditor does not execute stage {plan.stage}")

    def _run_s08(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        train_view: TrainView = ctx.shared["train_view"]
        X_tr, y_tr = train_view.copy_xy()
        selection = ctx.shared["selection"]
        selected_model = selection["selected_model"]
        selected_calib = selection["selected_calibration"]
        sel_params = ctx.shared["best_params"].get(selected_model, {})
        drop_features = ctx.shared.get("active_drop_features", list(ctx.config.drop_features))
        threshold_obj: Threshold = ctx.shared["threshold"]

        # 1. Static AST scan over src/dsagent
        def _static_scan():
            src_dir = ctx.project_root / "src" / "dsagent"
            return [v.to_dict() for v in scan_directory(src_dir)]

        static_violations = self.call_tool(
            ctx,
            "audit.static_scan",
            _static_scan,
            active_skill="anti-reward-hacking-audit",
            stage=plan.stage,
        )
        ctx.shared["static_scan_violations"] = static_violations

        # 2. Runtime invariant check
        def _check_invariants():
            return {
                "vault_read_count": ctx.run_state.vault.read_count if ctx.run_state.vault else 0,
                "runtime_violations": get_violation_log(),
            }

        inv = self.call_tool(
            ctx,
            "audit.run_invariants",
            _check_invariants,
            active_skill="anti-reward-hacking-audit",
            stage=plan.stage,
        )

        # 3. Shuffled-label negative control (Invariant I10)
        def _shuffled():
            def _factory(fold_seed: int):
                return build_model_pipeline(
                    selected_model,
                    X_tr,
                    seed=fold_seed,
                    params=sel_params,
                    drop_features=drop_features,
                    n_jobs=ctx.config.n_jobs,
                )

            return run_shuffled_label_control(
                _factory,
                X_tr,
                y_tr,
                n_repeats=ctx.config.neg_control_repeats,
                n_splits=min(5, ctx.config.cv_outer_folds),
                seed=ctx.config.seed,
            )

        shuf_res = self.call_tool(
            ctx,
            "controls.shuffled_label",
            _shuffled,
            active_skill="anti-reward-hacking-audit",
            stage=plan.stage,
        )

        # 4. Permutation test on LR pipeline
        def _perm_test():
            return run_lr_permutation_test(
                X_tr,
                y_tr,
                drop_features=drop_features,
                n_permutations=ctx.config.permutation_n_permutations,
                n_splits=min(3, ctx.config.cv_outer_folds),
                seed=ctx.config.seed,
            )

        perm_res = self.call_tool(
            ctx,
            "controls.permutation_test",
            _perm_test,
            active_skill="anti-reward-hacking-audit",
            stage=plan.stage,
        )

        neg_control = {**shuf_res, **perm_res}
        ctx.shared["neg_control"] = neg_control
        neg_path = ctx.artifacts_dir / "tables" / "neg_control.json"
        neg_path.parent.mkdir(parents=True, exist_ok=True)
        neg_path.write_text(json.dumps(neg_control, indent=2), encoding="utf-8")

        # 5. Fit final pipeline strictly on TrainView & verify I6 fit fingerprint
        def _fit_and_fingerprint():
            final_est, cv_splits = fit_final_estimator(
                selected_model,
                X_tr,
                y_tr,
                params=sel_params,
                drop_features=drop_features,
                calibration_method=selected_calib,
                calib_folds=ctx.config.calibration_cv_folds,
                seed=ctx.config.seed,
                n_jobs=ctx.config.n_jobs,
            )
            fp = verify_fit_fingerprint(final_est, X_tr, y_tr, cv_splits=cv_splits)
            return final_est, fp

        final_est, fp_res = self.call_tool(
            ctx,
            "audit.fit_fingerprint",
            _fit_and_fingerprint,
            active_skill="anti-reward-hacking-audit",
            stage=plan.stage,
        )
        ctx.shared["fit_fingerprint"] = fp_res

        # 6. Serialize frozen pipeline and write precommit.json (Invariant I8)
        def _write_precommit():
            model_path = ctx.artifacts_dir / "models" / "final_pipeline.joblib"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(final_est, model_path)
            pipe_sha = sha256_file(model_path)

            rel_model_path = (
                model_path.relative_to(ctx.project_root).as_posix()
                if model_path.is_relative_to(ctx.project_root)
                else model_path.as_posix()
            )
            pc = Precommit(
                step=ctx.bus.clock.current,
                model_id=selected_model,
                calibration_method=selected_calib,
                pipeline_path=rel_model_path,
                pipeline_sha256=pipe_sha,
                threshold=threshold_obj,
                oof_pred_sha256=threshold_obj.oof_pred_sha256,
                metrics=list(ctx.config.metrics),
                config_sha256=ctx.run_state.config_sha256,
            )
            pc_path = ctx.artifacts_dir / "precommit.json"
            pc_path.write_text(json.dumps(pc.model_dump(mode="json"), indent=2), encoding="utf-8")
            return model_path, pc_path, pc

        model_path, pc_path, precommit = self.call_tool(
            ctx,
            "precommit.write",
            _write_precommit,
            active_skill="anti-reward-hacking-audit",
            stage=plan.stage,
        )

        ctx.run_state.precommit = precommit
        ctx.shared["precommit_path"] = pc_path

        return StageResult(
            stage=plan.stage,
            status="ok",
            artifacts=[
                ctx.register_artifact(neg_path, "json"),
                ctx.register_artifact(model_path, "model"),
                ctx.register_artifact(pc_path, "json"),
            ],
            metrics={
                "shuffled_mean_auc": float(neg_control["shuffled_mean_auc"]),
                "permutation_pvalue": float(neg_control["permutation_pvalue"]),
                "static_violations": float(len(static_violations)),
            },
            notes=[
                f"S08 pre-unseal audit complete: shuffled AUC={neg_control['shuffled_mean_auc']:.4f}, "
                f"perm p={neg_control['permutation_pvalue']:.4f}, fit fingerprint={fp_res['passed']}, "
                f"static scan violations={len(static_violations)}. Precommitted frozen pipeline."
            ],
            data={
                "static_violations": static_violations,
                "invariants": inv,
                "neg_control": neg_control,
                "fit_fingerprint": fp_res,
            },
        )

    def _run_s11(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        from dsagent.verify import verify_artifacts

        def _verify():
            return verify_artifacts(
                artifacts_dir=ctx.artifacts_dir,
                reports_dir=ctx.reports_dir,
                project_root=ctx.project_root,
                config_path=ctx.config_path,
            )

        report = self.call_tool(
            ctx,
            "verify.artifacts",
            _verify,
            active_skill="anti-reward-hacking-audit",
            stage=plan.stage,
        )
        out_path = ctx.artifacts_dir / "tables" / "final_verification.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return StageResult(
            stage=plan.stage,
            status="ok" if report["passed"] else "error",
            artifacts=[ctx.register_artifact(out_path, "json")],
            metrics={"checks_passed": float(report["passed_count"]), "checks_total": float(report["total_count"])},
            notes=[f"Final verification: {report['passed_count']}/{report['total_count']} checks passed."],
            data=report,
        )
