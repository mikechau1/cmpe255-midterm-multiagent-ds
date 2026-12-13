"""EDAAgent specialist executing train-only exploratory analysis and 9 matplotlib plots."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from dsagent.agents.base import Agent, AgentContext
from dsagent.ds.plots import generate_eda_figures
from dsagent.ds.split import TrainView
from dsagent.schemas import StagePlan, StageResult


class EDAAgent(Agent):
    def __init__(self) -> None:
        super().__init__(name="EDAAgent", bound_skills=("eda-visualization",))

    def execute(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        train_view: TrainView = ctx.shared["train_view"]
        X_tr, y_tr = train_view.copy_xy()

        def _eda_summary() -> dict[str, Any]:
            miss_pct = {
                c: round(float(X_tr[c].isna().mean() * 100.0), 4)
                for c in X_tr.columns
                if X_tr[c].isna().any()
            }
            edu_pairs = X_tr[["education", "education-num"]].drop_duplicates()
            edu_one_to_one = (
                edu_pairs["education"].nunique() == len(edu_pairs)
                and edu_pairs["education-num"].nunique() == len(edu_pairs)
            )
            num_summary = {}
            for col in ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]:
                s = X_tr[col]
                num_summary[col] = {
                    "mean": round(float(s.mean()), 4),
                    "std": round(float(s.std()), 4),
                    "median": round(float(s.median()), 4),
                    "min": float(s.min()),
                    "max": float(s.max()),
                    "zero_pct": round(float((s == 0).mean() * 100.0), 2),
                }
            return {
                "train_data_sha256": train_view.train_data_sha256,
                "n_train": int(len(X_tr)),
                "pos_rate_train": round(float(y_tr.mean()), 6),
                "missing_pct_train": miss_pct,
                "education_exact_1to1": bool(edu_one_to_one),
                "education_unique_pairs": int(len(edu_pairs)),
                "numeric_summary": num_summary,
            }

        summary = self.call_tool(
            ctx, "eda.summary", _eda_summary, active_skill="eda-visualization", stage=plan.stage
        )

        def _mutual_info() -> dict[str, float]:
            X_enc = pd.DataFrame(index=X_tr.index)
            discrete_mask: list[bool] = []
            for col in X_tr.columns:
                if pd.api.types.is_numeric_dtype(X_tr[col]):
                    X_enc[col] = X_tr[col].fillna(X_tr[col].median()).astype(float)
                    discrete_mask.append(False)
                else:
                    codes, _ = pd.factorize(X_tr[col].fillna("Missing").astype(str), sort=True)
                    X_enc[col] = codes
                    discrete_mask.append(True)
            mi = mutual_info_classif(
                X_enc.to_numpy(),
                y_tr.to_numpy(),
                discrete_features=np.array(discrete_mask, dtype=bool),
                random_state=ctx.config.seed,
            )
            return {col: round(float(v), 6) for col, v in zip(X_tr.columns, mi)}

        mi_scores = self.call_tool(
            ctx, "eda.mutual_info", _mutual_info, active_skill="eda-visualization", stage=plan.stage
        )
        summary["mutual_information"] = mi_scores

        fig_dir = ctx.reports_dir / "figures"

        def _plot_eda() -> list[str]:
            return generate_eda_figures(X_tr, y_tr, mi_scores, fig_dir)

        generated_figs = self.call_tool(
            ctx, "plots.eda", _plot_eda, active_skill="eda-visualization", stage=plan.stage
        )
        summary["figures"] = generated_figs

        out_path = ctx.artifacts_dir / "tables" / "eda_summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        ctx.shared["eda_summary"] = summary

        artifacts = [ctx.register_artifact(out_path, "json")]
        for fname in generated_figs:
            artifacts.append(ctx.register_artifact(fig_dir / fname, "figure"))

        return StageResult(
            stage=plan.stage,
            status="ok",
            artifacts=artifacts,
            metrics={
                "n_figures": float(len(generated_figs)),
                "mi_fnlwgt": float(mi_scores.get("fnlwgt", 0.0)),
                "mi_relationship": float(mi_scores.get("relationship", 0.0)),
            },
            notes=[
                f"Train-only EDA complete ({len(generated_figs)} figures). "
                f"Confirmed education<->education-num 1:1={summary['education_exact_1to1']} "
                f"and fnlwgt MI={mi_scores.get('fnlwgt', 0.0):.4f}."
            ],
            data={
                "eda_data_sha256": train_view.train_data_sha256,
                "expected_figures": generated_figs,
            },
        )
