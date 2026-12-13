"""Evaluator specialist executing S07_oof_eval: OOF metrics, 1-SE selection, calibration, threshold, slices."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from dsagent.agents.base import Agent, AgentContext
from dsagent.ds.calibration import compare_calibration_oof
from dsagent.ds.evaluation import (
    compute_binary_metrics,
    compute_error_profile,
    evaluate_model_outer_cv,
    select_model_one_se,
)
from dsagent.ds.fairness import compute_slice_metrics, run_sensitive_attribute_ablation_oof
from dsagent.ds.plots import generate_oof_evaluation_figures
from dsagent.ds.split import TrainView
from dsagent.ds.thresholds import derive_threshold_from_oof
from dsagent.schemas import StagePlan, StageResult


class Evaluator(Agent):
    def __init__(self) -> None:
        super().__init__(
            name="Evaluator",
            bound_skills=("evaluation-calibration", "fairness-slice-diagnostics"),
        )

    def execute(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        train_view: TrainView = ctx.shared["train_view"]
        X_tr, y_tr = train_view.copy_xy()
        drop_features = ctx.shared.get("active_drop_features", list(ctx.config.drop_features))
        best_params: dict[str, dict[str, Any]] = ctx.shared["best_params"]
        baseline_evals: dict[str, Any] = ctx.shared.get("baseline_evals", {})

        # 1. Outer stratified OOF evaluation for baselines + all tuned models
        def _eval_all_oof():
            rows: list[dict[str, Any]] = []
            oof_probs_map: dict[str, np.ndarray] = {}

            for bm in ("dummy_prior", "dummy_stratified"):
                if bm in baseline_evals:
                    res = baseline_evals[bm]
                else:
                    res = evaluate_model_outer_cv(
                        bm,
                        X_tr,
                        y_tr,
                        drop_features=drop_features,
                        n_splits=ctx.config.cv_outer_folds,
                        seed=ctx.config.seed,
                        n_jobs=ctx.config.n_jobs,
                    )
                rows.append(res["summary"])
                oof_probs_map[bm] = res["oof_probs"]

            for m in ctx.config.models_to_tune:
                res = evaluate_model_outer_cv(
                    m,
                    X_tr,
                    y_tr,
                    params=best_params.get(m, {}),
                    drop_features=drop_features,
                    n_splits=ctx.config.cv_outer_folds,
                    seed=ctx.config.seed,
                    n_jobs=ctx.config.n_jobs,
                )
                rows.append(res["summary"])
                oof_probs_map[m] = res["oof_probs"]
            return rows, oof_probs_map

        metrics_rows, oof_probs_map = self.call_tool(
            ctx,
            "eval.cv_oof",
            _eval_all_oof,
            active_skill="evaluation-calibration",
            stage=plan.stage,
        )

        tables_dir = ctx.artifacts_dir / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        metrics_df = pd.DataFrame(metrics_rows)
        metrics_path = tables_dir / "metrics_oof.csv"
        metrics_df.to_csv(metrics_path, index=False)

        for m, probs in oof_probs_map.items():
            pd.DataFrame({"y_true": y_tr.to_numpy(), "y_prob": np.round(probs, 8)}).to_csv(
                tables_dir / f"oof_{m}.csv", index=False
            )

        # 2. 1-SE model selection
        def _select():
            return select_model_one_se(
                metrics_rows,
                primary_metric=ctx.config.primary_metric,
                complexity_order=ctx.config.complexity_order,
                n_folds=ctx.config.cv_outer_folds,
                rule=ctx.config.selection_rule,
            )

        selection = self.call_tool(
            ctx,
            "eval.select_model",
            _select,
            active_skill="evaluation-calibration",
            stage=plan.stage,
        )
        selected_model = selection["selected_model"]
        sel_params = best_params.get(selected_model, {})

        # 3. Nested OOF calibration comparison for selected model
        def _calib():
            return compare_calibration_oof(
                selected_model,
                X_tr,
                y_tr,
                params=sel_params,
                drop_features=drop_features,
                methods=ctx.config.calibration_methods,
                outer_folds=ctx.config.cv_outer_folds,
                calib_folds=ctx.config.calibration_cv_folds,
                seed=ctx.config.seed,
                n_jobs=ctx.config.n_jobs,
            )

        calib_res = self.call_tool(
            ctx,
            "calib.compare",
            _calib,
            active_skill="evaluation-calibration",
            stage=plan.stage,
        )
        selected_calib = calib_res["selected_calibration"]
        selected_oof_probs = calib_res["oof_probs_by_method"][selected_calib]

        # Save final calibrated OOF predictions used for threshold hashing
        selected_oof_path = tables_dir / f"oof_{selected_model}_selected.csv"
        pd.DataFrame(
            {"y_true": y_tr.to_numpy(), "y_prob": np.round(selected_oof_probs, 8)}
        ).to_csv(selected_oof_path, index=False)

        # 4. OOF-only threshold derivation (Invariant I7)
        def _threshold():
            return derive_threshold_from_oof(
                y_tr,
                selected_oof_probs,
                strategy=ctx.config.threshold_strategy,
            )

        threshold_obj, thr_curve_df = self.call_tool(
            ctx,
            "threshold.from_oof",
            _threshold,
            active_skill="evaluation-calibration",
            stage=plan.stage,
        )
        thr_curve_path = tables_dir / "threshold_curve_oof.csv"
        thr_curve_df.to_csv(thr_curve_path, index=False)

        # 5. Error analysis on OOF
        def _error_analysis():
            return compute_error_profile(X_tr, y_tr, selected_oof_probs, threshold_obj.value)

        error_df = self.call_tool(
            ctx,
            "eval.error_analysis",
            _error_analysis,
            active_skill="evaluation-calibration",
            stage=plan.stage,
        )
        error_path = tables_dir / "error_profile_oof.csv"
        error_df.to_csv(error_path, index=False)

        # 6. Permutation importance on validation folds for selected model
        def _perm_imp():
            res = evaluate_model_outer_cv(
                selected_model,
                X_tr,
                y_tr,
                params=sel_params,
                drop_features=drop_features,
                n_splits=min(3, ctx.config.cv_outer_folds),
                seed=ctx.config.seed,
                n_jobs=ctx.config.n_jobs,
                compute_perm_importance=True,
            )
            return res["perm_importance"]

        perm_df = self.call_tool(
            ctx,
            "eval.perm_importance",
            _perm_imp,
            active_skill="evaluation-calibration",
            stage=plan.stage,
        )
        perm_path = tables_dir / "perm_importance_oof.csv"
        perm_df.to_csv(perm_path, index=False)

        # 7. Fairness slices on OOF
        def _slices():
            return compute_slice_metrics(
                X_tr,
                y_tr,
                selected_oof_probs,
                threshold=threshold_obj.value,
                slice_columns=ctx.config.slice_columns,
                min_slice_n=ctx.config.min_slice_n,
            )

        slices_df, slice_info = self.call_tool(
            ctx,
            "fairness.slice_metrics",
            _slices,
            active_skill="fairness-slice-diagnostics",
            stage=plan.stage,
        )
        slices_path = tables_dir / "slices_oof.csv"
        slices_df.to_csv(slices_path, index=False)

        # 8. Diagnostic OOF ablation dropping sex and race (apples-to-apples: same fold count & uncalibrated OOF)
        sel_row = metrics_df[metrics_df["model"] == selected_model].iloc[0]

        def _ablation():
            return run_sensitive_attribute_ablation_oof(
                selected_model,
                X_tr,
                y_tr,
                params=sel_params,
                drop_features=drop_features,
                sensitive_columns=ctx.config.sensitive_columns,
                baseline_oof_probs=oof_probs_map[selected_model],
                baseline_auc=float(sel_row["roc_auc_oof"]),
                threshold=threshold_obj.value,
                min_slice_n=ctx.config.min_slice_n,
                n_splits=ctx.config.cv_outer_folds,
                seed=ctx.config.seed,
                n_jobs=ctx.config.n_jobs,
            )

        ablation = self.call_tool(
            ctx,
            "fairness.ablation",
            _ablation,
            active_skill="fairness-slice-diagnostics",
            stage=plan.stage,
        )
        ablation_path = tables_dir / "fairness_ablation_oof.json"
        ablation_path.write_text(json.dumps(ablation, indent=2), encoding="utf-8")

        # Compute apples-to-apples CV OOF metrics at the chosen OOF threshold (not default 0.5)
        cv_at_oof_thr = compute_binary_metrics(y_tr, selected_oof_probs, threshold=threshold_obj.value)

        # Save JSON artifacts
        selection_full = {
            **selection,
            "selected_calibration": selected_calib,
            "threshold": threshold_obj.model_dump(mode="json"),
            "selected_oof_path": str(selected_oof_path.relative_to(ctx.project_root)).replace("\\", "/")
            if selected_oof_path.is_relative_to(ctx.project_root)
            else str(selected_oof_path),
            "cv_metrics_at_oof_threshold": cv_at_oof_thr,
        }
        sel_path = tables_dir / "selection.json"
        sel_path.write_text(json.dumps(selection_full, indent=2), encoding="utf-8")

        calib_serializable = {
            "model": calib_res["model"],
            "selected_calibration": selected_calib,
            "selection_criterion": calib_res["selection_criterion"],
            "methods": calib_res["methods"],
        }
        calib_path = tables_dir / "calibration_oof.json"
        calib_path.write_text(json.dumps(calib_serializable, indent=2), encoding="utf-8")

        # Generate OOF figures 10-16
        fig_dir = ctx.reports_dir / "figures"
        oof_figs = generate_oof_evaluation_figures(
            y_train=y_tr,
            oof_probs_by_model=oof_probs_map,
            metrics_df=metrics_df,
            calibration_oof=calib_res,
            threshold_curve_df=thr_curve_df,
            chosen_threshold=threshold_obj.value,
            selected_model=selected_model,
            selected_oof_probs=selected_oof_probs,
            perm_df=perm_df,
            slices_oof_df=slices_df,
            fig_dir=fig_dir,
        )

        # Store in shared context
        ctx.shared["metrics_oof_df"] = metrics_df
        ctx.shared["selection"] = selection_full
        ctx.shared["calibration_oof"] = calib_serializable
        ctx.shared["threshold"] = threshold_obj
        ctx.shared["slices_oof_info"] = slice_info
        ctx.shared["fairness_ablation"] = ablation

        dum_auc = float(metrics_df[metrics_df["model"] == "dummy_prior"].iloc[0]["roc_auc_mean"])
        sel_auc = float(sel_row["roc_auc_mean"])

        computed_metrics = [
            m for m in ctx.config.metrics if f"{m}_mean" in metrics_df.columns
        ]
        artifacts = [
            ctx.register_artifact(metrics_path, "table"),
            ctx.register_artifact(sel_path, "json"),
            ctx.register_artifact(calib_path, "json"),
            ctx.register_artifact(error_path, "table"),
            ctx.register_artifact(perm_path, "table"),
            ctx.register_artifact(slices_path, "table"),
            ctx.register_artifact(ablation_path, "json"),
            *[ctx.register_artifact(fig_dir / f, "figure") for f in oof_figs],
        ]

        return StageResult(
            stage=plan.stage,
            status="ok",
            artifacts=artifacts,
            metrics={
                "selected_oof_roc_auc": sel_auc,
                "selected_oof_pr_auc": float(sel_row["pr_auc_mean"]),
                "selected_oof_brier": float(calib_res["methods"][selected_calib]["brier_score"]),
                "oof_threshold": float(threshold_obj.value),
            },
            notes=[
                f"Selected '{selected_model}' via 1-SE rule (OOF ROC-AUC={sel_auc:.4f}, "
                f"calibration='{selected_calib}', OOF threshold={threshold_obj.value:.4f})."
            ],
            data={
                "expected_metrics": list(ctx.config.metrics),
                "computed_metrics": computed_metrics,
                "selected_oof_auc": sel_auc,
                "dummy_oof_auc": dum_auc,
                "slice_groups": slice_info["slice_groups"],
                "suppressed_slices": slice_info["suppressed_slices"],
            },
        )
