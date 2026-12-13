"""HoldoutAgent: sole holder of HoldoutAccessToken; unseals once, scores frozen pipeline, issues certificate."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from dsagent.agents.base import Agent, AgentContext
from dsagent.audit.leakage_checks import assert_pipeline_only
from dsagent.determinism import sha256_file
from dsagent.ds.evaluation import compute_binary_metrics
from dsagent.ds.fairness import compute_slice_metrics
from dsagent.ds.plots import generate_holdout_figures
from dsagent.ds.split import HoldoutAccessToken, HoldoutVault
from dsagent.schemas import HoldoutCertificate, MsgType, StagePlan, StageResult


class HoldoutAgent(Agent):
    """Sole agent authorized to call vault.unseal(); never refits any estimator."""

    def __init__(self) -> None:
        super().__init__(
            name="HoldoutAgent",
            bound_skills=("honest-holdout", "fairness-slice-diagnostics"),
        )

    def execute(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        if ctx.shared.get("s08_verdict") != "PASS":
            raise PermissionError("Refusing hold-out unseal: S08 pre-unseal audit did not PASS.")

        pc = ctx.run_state.precommit
        sp = ctx.run_state.split
        if pc is None or sp is None:
            raise PermissionError("Refusing hold-out unseal: split_manifest or precommit missing.")

        if pc.threshold.source != "oof":
            raise PermissionError(
                f"Refusing hold-out evaluation: threshold source must be 'oof', got '{pc.threshold.source}'."
            )

        pipeline_path = Path(pc.pipeline_path)
        if not pipeline_path.is_absolute():
            pipeline_path = (ctx.project_root / pipeline_path).resolve()
        actual_pipe_sha = sha256_file(pipeline_path)
        if actual_pipe_sha != pc.pipeline_sha256:
            raise ValueError(
                f"Precommit mismatch! Expected pipeline sha {pc.pipeline_sha256}, got {actual_pipe_sha}. "
                "Vault remains sealed."
            )

        token: HoldoutAccessToken | None = ctx.shared.pop("holdout_access_token", None)
        vault: HoldoutVault = ctx.shared["vault"]
        split_manifest_path = ctx.artifacts_dir / "split_manifest.json"
        precommit_path = ctx.artifacts_dir / "precommit.json"
        split_manifest_sha = sha256_file(split_manifest_path)
        precommit_sha = sha256_file(precommit_path)

        unseal_step = ctx.bus.clock.current + 1

        def _unseal():
            return vault.unseal(
                token,
                expected_file_sha256=sp.test_file_sha256,
                step=unseal_step,
                split_manifest_sha256=split_manifest_sha,
                config_sha256=ctx.run_state.config_sha256,
            )

        X_holdout, y_holdout, vault_state, ledger_count = self.call_tool(
            ctx,
            "vault.unseal",
            _unseal,
            active_skill="honest-holdout",
            stage=plan.stage,
        )
        ctx.run_state.vault = vault_state

        def _score_frozen():
            est = joblib.load(pipeline_path)
            assert_pipeline_only(est)
            probs = est.predict_proba(X_holdout)[:, 1]
            t_metrics = compute_binary_metrics(y_holdout, probs, threshold=pc.threshold.value)
            figs = generate_holdout_figures(
                y_holdout=y_holdout,
                holdout_probs=probs,
                selected_model=pc.model_id,
                calibration_method=pc.calibration_method,
                test_metrics=t_metrics,
                fig_dir=ctx.reports_dir / "figures",
            )
            return probs, t_metrics, figs

        holdout_probs, test_metrics, holdout_figs = self.call_tool(
            ctx,
            "eval.score_frozen",
            _score_frozen,
            active_skill="honest-holdout",
            stage=plan.stage,
        )

        def _test_slices():
            return compute_slice_metrics(
                X_holdout,
                y_holdout,
                holdout_probs,
                threshold=pc.threshold.value,
                slice_columns=ctx.config.slice_columns,
                min_slice_n=ctx.config.min_slice_n,
            )

        slices_test_df, slice_test_info = self.call_tool(
            ctx,
            "fairness.slice_metrics",
            _test_slices,
            active_skill="fairness-slice-diagnostics",
            stage=plan.stage,
        )

        # Release hold-out data from memory immediately
        del X_holdout, y_holdout, holdout_probs

        tables_dir = ctx.artifacts_dir / "tables"
        metrics_test_path = tables_dir / "metrics_test.csv"
        pd.DataFrame([{"model": pc.model_id, "calibration": pc.calibration_method, **test_metrics}]).to_csv(
            metrics_test_path, index=False
        )
        slices_test_path = tables_dir / "slices_test.csv"
        slices_test_df.to_csv(slices_test_path, index=False)

        sel = ctx.shared["selection"]
        cv_auc_mean = float(sel["selected_mean"])
        cv_auc_std = float(sel["selected_std"])
        test_auc = float(test_metrics["roc_auc"])
        abs_gap = round(abs(cv_auc_mean - test_auc), 6)
        tol = round(max(ctx.config.cv_test_gap_abs_tol, ctx.config.cv_test_gap_k_std * cv_auc_std), 6)
        gap_info = {
            "cv_roc_auc_mean": cv_auc_mean,
            "cv_roc_auc_std": cv_auc_std,
            "test_roc_auc": test_auc,
            "signed_diff_test_minus_cv": round(test_auc - cv_auc_mean, 6),
            "abs_gap": abs_gap,
            "tolerance": tol,
            "within_tolerance": abs_gap <= tol,
        }

        warnings: list[str] = list(ctx.run_state.warnings)
        if not gap_info["within_tolerance"]:
            warnings.append(
                f"G_CV_TEST_GAP WARN: |CV - Test| AUC = {abs_gap:.4f} > tolerance {tol:.4f} (reported, never tuned)."
            )
        if test_auc > ctx.config.implausible_auc_max:
            warnings.append(
                f"G_IMPLAUSIBLE_SCORE WARN: Test ROC-AUC {test_auc:.4f} > {ctx.config.implausible_auc_max}."
            )

        def _issue_cert():
            cert = HoldoutCertificate(
                run_id=ctx.run_state.run_id,
                split_manifest_sha256=split_manifest_sha,
                precommit_sha256=precommit_sha,
                pipeline_sha256=actual_pipe_sha,
                test_file_sha256=sp.test_file_sha256,
                unseal_step=unseal_step,
                read_count=vault_state.read_count,  # type: ignore[arg-type]
                selected_model=pc.model_id,
                calibration_method=pc.calibration_method,
                threshold=pc.threshold,
                test_metrics=test_metrics,
                cv_metrics=sel["cv_metrics_at_oof_threshold"],
                gap=gap_info,
                neg_control=ctx.shared["neg_control"],
                warnings=warnings,
                ledger_unseals_for_split=ledger_count,
            )
            cert_path = ctx.artifacts_dir / "holdout_certificate.json"
            cert_path.write_text(json.dumps(cert.model_dump(mode="json"), indent=2), encoding="utf-8")
            return cert, cert_path

        cert, cert_path = self.call_tool(
            ctx,
            "cert.issue",
            _issue_cert,
            active_skill="honest-holdout",
            stage=plan.stage,
        )
        ctx.run_state.certificate = cert
        ctx.shared["slices_test_info"] = slice_test_info

        ctx.bus.emit(
            sender=self.name,
            recipient="StageOrchestrator",
            msg_type=MsgType.CERT,
            stage=plan.stage,
            payload=cert.model_dump(mode="json"),
            skill_refs=self.skill_refs(ctx.registry),
        )

        fig_dir = ctx.reports_dir / "figures"
        artifacts = [
            ctx.register_artifact(cert_path, "json"),
            ctx.register_artifact(metrics_test_path, "table"),
            ctx.register_artifact(slices_test_path, "table"),
            *[ctx.register_artifact(fig_dir / f, "figure") for f in holdout_figs],
        ]

        return StageResult(
            stage=plan.stage,
            status="ok",
            artifacts=artifacts,
            metrics={
                "test_roc_auc": test_metrics["roc_auc"],
                "test_pr_auc": test_metrics["pr_auc"],
                "test_f1": test_metrics["f1"],
                "test_brier_score": test_metrics["brier_score"],
            },
            notes=[
                f"Honest hold-out scored ONCE (read_count=1): ROC-AUC={test_metrics['roc_auc']:.4f}, "
                f"PR-AUC={test_metrics['pr_auc']:.4f}, F1={test_metrics['f1']:.4f}, "
                f"|CV-Test| gap={abs_gap:.4f}."
            ],
            data={
                "gap": gap_info,
                "test_roc_auc": test_auc,
                "slice_groups": slice_test_info["slice_groups"],
                "suppressed_slices": slice_test_info["suppressed_slices"],
            },
        )
