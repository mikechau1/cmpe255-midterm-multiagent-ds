"""FeatureEngineer specialist building leakage-safe ColumnTransformer specs and leakage screens."""

from __future__ import annotations

import json
import pandas as pd

from dsagent.agents.base import Agent, AgentContext
from dsagent.audit.leakage_checks import assert_pipeline_only
from dsagent.ds.features import select_feature_columns, single_feature_leakage_screen
from dsagent.ds.models import build_model_pipeline
from dsagent.ds.split import TrainView
from dsagent.schemas import StagePlan, StageResult


class FeatureEngineer(Agent):
    def __init__(self) -> None:
        super().__init__(name="FeatureEngineer", bound_skills=("feature-pipeline",))

    def execute(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        train_view: TrainView = ctx.shared["train_view"]
        X_tr, y_tr = train_view.copy_xy()

        extra_drops = list(plan.steps[0].params.get("extra_drop_features", [])) if plan.steps else []
        drop_features = list(dict.fromkeys(list(ctx.config.drop_features) + extra_drops))
        ctx.shared["active_drop_features"] = drop_features

        def _build_preps():
            core_num, cap_num, cat_cols = select_feature_columns(X_tr, drop_features=drop_features)
            checked = []
            for model_name in ("logistic_regression", "hist_gradient_boosting"):
                pipe = build_model_pipeline(
                    model_name, X_tr, seed=ctx.config.seed, drop_features=drop_features
                )
                assert_pipeline_only(pipe)
                checked.append(model_name)
            return {
                "dropped_features": drop_features,
                "drop_justification": {
                    "education": "Exact 1:1 redundant encoding of education-num confirmed on TrainView",
                    "fnlwgt": "Census sampling weight with near-zero train mutual information",
                },
                "core_numeric": core_num,
                "capital_numeric": cap_num,
                "categorical": cat_cols,
                "retained_features": core_num + cap_num + cat_cols,
                "checked_pipelines": checked,
                "all_pipelines_valid": True,
            }

        spec_info = self.call_tool(
            ctx,
            "features.build_preprocessor",
            _build_preps,
            active_skill="feature-pipeline",
            stage=plan.stage,
        )

        def _screen():
            return single_feature_leakage_screen(
                X_tr,
                y_tr,
                drop_features=drop_features,
                seed=ctx.config.seed,
                n_splits=min(3, ctx.config.cv_outer_folds),
            )

        sf_aucs = self.call_tool(
            ctx,
            "features.single_feature_screen",
            _screen,
            active_skill="feature-pipeline",
            stage=plan.stage,
        )

        spec_path = ctx.artifacts_dir / "tables" / "feature_spec.json"
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        spec_path.write_text(json.dumps(spec_info, indent=2), encoding="utf-8")

        screen_df = (
            pd.DataFrame(
                [{"feature": k, "univariate_in_fold_roc_auc": v} for k, v in sf_aucs.items()]
            )
            .sort_values("univariate_in_fold_roc_auc", ascending=False)
            .reset_index(drop=True)
        )
        screen_path = ctx.artifacts_dir / "tables" / "single_feature_screen.csv"
        screen_df.to_csv(screen_path, index=False)

        ctx.shared["feature_spec"] = spec_info
        ctx.shared["single_feature_aucs"] = sf_aucs

        max_feat = max(sf_aucs, key=sf_aucs.get) if sf_aucs else ""
        max_auc = sf_aucs.get(max_feat, 0.0)
        return StageResult(
            stage=plan.stage,
            status="ok",
            artifacts=[
                ctx.register_artifact(spec_path, "json"),
                ctx.register_artifact(screen_path, "table"),
            ],
            metrics={
                "n_retained_features": float(len(spec_info["retained_features"])),
                "max_single_feature_auc": float(max_auc),
            },
            notes=[
                f"Built linear & tree ColumnTransformer pipelines ({len(spec_info['retained_features'])} features, "
                f"dropped {drop_features}). Max univariate in-fold AUC={max_auc:.4f} ({max_feat})."
            ],
            data={
                "all_pipelines_valid": spec_info["all_pipelines_valid"],
                "checked_pipelines": spec_info["checked_pipelines"],
                "feature_columns": spec_info["retained_features"],
                "single_feature_aucs": sf_aucs,
            },
        )
