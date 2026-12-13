"""Modeler specialist agent executing S05_baselines and S06_tuning."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from dsagent.agents.base import Agent, AgentContext
from dsagent.ds.evaluation import evaluate_model_outer_cv
from dsagent.ds.split import TrainView
from dsagent.ds.tuning import tune_model_optuna
from dsagent.schemas import StagePlan, StageResult


class Modeler(Agent):
    def __init__(self) -> None:
        super().__init__(name="Modeler", bound_skills=("modeling-baselines-tuning",))

    def execute(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        if plan.stage == "S05_baselines":
            return self._run_s05(ctx, plan)
        if plan.stage == "S06_tuning":
            return self._run_s06(ctx, plan)
        raise ValueError(f"Modeler does not handle stage {plan.stage}")

    def _run_s05(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        train_view: TrainView = ctx.shared["train_view"]
        X_tr, y_tr = train_view.copy_xy()
        drop_features = ctx.shared.get("active_drop_features", list(ctx.config.drop_features))

        def _train_baselines() -> tuple[list[dict[str, Any]], dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            oof_store: dict[str, Any] = {}
            for m in ("dummy_prior", "dummy_stratified", "logistic_regression"):
                res = evaluate_model_outer_cv(
                    m,
                    X_tr,
                    y_tr,
                    drop_features=drop_features,
                    n_splits=ctx.config.cv_outer_folds,
                    seed=ctx.config.seed,
                    n_jobs=ctx.config.n_jobs,
                )
                rows.append(res["summary"])
                oof_store[m] = res
            return rows, oof_store

        rows, oof_store = self.call_tool(
            ctx,
            "models.train_baselines",
            _train_baselines,
            active_skill="modeling-baselines-tuning",
            stage=plan.stage,
        )

        df = pd.DataFrame(rows)
        out_path = ctx.artifacts_dir / "tables" / "baselines_oof.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

        ctx.shared["baseline_models"] = [r["model"] for r in rows]
        ctx.shared["baseline_evals"] = oof_store
        lr_auc = float(oof_store["logistic_regression"]["summary"]["roc_auc_mean"])
        dum_auc = float(oof_store["dummy_prior"]["summary"]["roc_auc_mean"])

        return StageResult(
            stage=plan.stage,
            status="ok",
            artifacts=[ctx.register_artifact(out_path, "table")],
            metrics={"dummy_prior_roc_auc": dum_auc, "lr_baseline_roc_auc": lr_auc},
            notes=[
                f"Baselines complete: dummy_prior AUC={dum_auc:.4f}, "
                f"logistic_regression AUC={lr_auc:.4f}."
            ],
            data={
                "study_train_hashes": {"baselines": train_view.train_data_sha256},
                "trial_counts": {"baselines": 0},
                "max_trials": ctx.config.optuna_trials,
            },
        )

    def _run_s06(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        train_view: TrainView = ctx.shared["train_view"]
        drop_features = ctx.shared.get("active_drop_features", list(ctx.config.drop_features))
        compact = bool(plan.steps[0].params.get("compact_search_space", False)) if plan.steps else False

        def _tune_all():
            all_trials: list[dict[str, Any]] = []
            best_params_map: dict[str, dict[str, Any]] = {}
            study_hashes: dict[str, str] = {}
            trial_counts: dict[str, int] = {}
            study_metas: dict[str, Any] = {}

            for idx, m in enumerate(ctx.config.models_to_tune):
                best_p, trial_rows, meta = tune_model_optuna(
                    m,
                    train_view,
                    drop_features=drop_features,
                    n_trials=ctx.config.optuna_trials,
                    timeout_sec=ctx.config.optuna_timeout_sec,
                    inner_folds=ctx.config.cv_inner_folds,
                    inner_seed=ctx.config.cv_inner_seed,
                    seed=ctx.config.seed + idx * 17,
                    n_jobs=ctx.config.n_jobs,
                    compact=compact,
                )
                all_trials.extend(trial_rows)
                best_params_map[m] = best_p
                study_hashes[m] = meta["train_sha256"]
                trial_counts[m] = meta["n_trials_run"]
                study_metas[m] = meta
            return all_trials, best_params_map, study_hashes, trial_counts, study_metas

        all_trials, best_params_map, study_hashes, trial_counts, study_metas = self.call_tool(
            ctx,
            "tuning.optuna_search",
            _tune_all,
            active_skill="modeling-baselines-tuning",
            stage=plan.stage,
        )

        trials_path = ctx.artifacts_dir / "tables" / "tuning_trials.csv"
        trials_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_trials).to_csv(trials_path, index=False)

        best_path = ctx.artifacts_dir / "tables" / "best_params.json"
        best_path.write_text(json.dumps(study_metas, indent=2), encoding="utf-8")

        ctx.shared["best_params"] = best_params_map
        ctx.shared["tuning_metas"] = study_metas

        metrics = {f"{m}_inner_roc_auc": float(study_metas[m]["best_inner_roc_auc"]) for m in study_metas}
        return StageResult(
            stage=plan.stage,
            status="ok",
            artifacts=[
                ctx.register_artifact(trials_path, "table"),
                ctx.register_artifact(best_path, "json"),
            ],
            metrics=metrics,
            notes=[
                f"Tuned {len(best_params_map)} model families via inner-{ctx.config.cv_inner_folds}-fold Optuna TPE "
                f"(budget <= {ctx.config.optuna_trials} trials each)."
            ],
            data={
                "study_train_hashes": study_hashes,
                "trial_counts": trial_counts,
                "max_trials": ctx.config.optuna_trials,
            },
        )
