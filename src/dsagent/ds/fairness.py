"""Subgroup fairness slice diagnostics and OOF sensitive-attribute ablation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dsagent.ds.evaluation import evaluate_model_outer_cv


def add_age_band(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "age" in out.columns and "age_band" not in out.columns:
        out["age_band"] = pd.cut(
            out["age"],
            bins=[0, 29, 45, 60, 120],
            labels=["<30", "30-45", "46-60", ">60"],
        ).astype(str)
    return out


def compute_slice_metrics(
    X_eval: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float,
    slice_columns: list[str],
    min_slice_n: int = 50,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute subgroup metrics per slice; suppress slices with n < min_slice_n."""
    df = add_age_band(X_eval)
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    yhat = (yp >= threshold).astype(int)

    rows: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    group_summaries: dict[str, dict[str, float]] = {}

    for col in slice_columns:
        if col not in df.columns:
            continue
        vals = df[col].fillna("Missing").astype(str)
        tprs: list[float] = []
        fprs: list[float] = []
        sel_rates: list[float] = []

        for grp in sorted(vals.unique()):
            mask = (vals == grp).to_numpy()
            n = int(mask.sum())
            if n < min_slice_n:
                suppressed.append({"slice_col": col, "group": grp, "n": n})
                continue
            yt_g = yt[mask]
            yp_g = yp[mask]
            yh_g = yhat[mask]
            pos_cnt = int((yt_g == 1).sum())
            neg_cnt = int((yt_g == 0).sum())
            tpr = float(((yt_g == 1) & (yh_g == 1)).sum() / pos_cnt) if pos_cnt > 0 else np.nan
            fpr = float(((yt_g == 0) & (yh_g == 1)).sum() / neg_cnt) if neg_cnt > 0 else np.nan
            sel = float(yh_g.mean())
            auc = float(roc_auc_score(yt_g, yp_g)) if (pos_cnt > 0 and neg_cnt > 0) else np.nan
            rows.append(
                {
                    "slice_col": col,
                    "group": grp,
                    "n": n,
                    "base_rate": round(float(yt_g.mean()), 6),
                    "roc_auc": round(auc, 6) if not np.isnan(auc) else np.nan,
                    "tpr": round(tpr, 6) if not np.isnan(tpr) else np.nan,
                    "fpr": round(fpr, 6) if not np.isnan(fpr) else np.nan,
                    "selection_rate": round(sel, 6),
                }
            )
            if not np.isnan(tpr):
                tprs.append(tpr)
            if not np.isnan(fpr):
                fprs.append(fpr)
            sel_rates.append(sel)

        dp_diff = float(max(sel_rates) - min(sel_rates)) if len(sel_rates) >= 2 else 0.0
        tpr_diff = float(max(tprs) - min(tprs)) if len(tprs) >= 2 else 0.0
        fpr_diff = float(max(fprs) - min(fprs)) if len(fprs) >= 2 else 0.0
        eo_diff = max(tpr_diff, fpr_diff)
        group_summaries[col] = {
            "demographic_parity_diff": round(dp_diff, 6),
            "equalized_odds_diff": round(eo_diff, 6),
            "tpr_diff": round(tpr_diff, 6),
            "fpr_diff": round(fpr_diff, 6),
        }

    return pd.DataFrame(rows), {
        "slice_groups": list(group_summaries.keys()),
        "group_summaries": group_summaries,
        "suppressed_slices": suppressed,
    }


def run_sensitive_attribute_ablation_oof(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    params: dict[str, Any],
    drop_features: list[str],
    sensitive_columns: list[str],
    baseline_oof_probs: np.ndarray,
    baseline_auc: float,
    threshold: float,
    min_slice_n: int,
    n_splits: int = 5,
    seed: int = 255,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Diagnostic OOF ablation dropping sex & race; reports delta AUC and delta equalized odds."""
    ablated = evaluate_model_outer_cv(
        model_name,
        X_train,
        y_train,
        params=params,
        drop_features=drop_features,
        exclude_columns=sensitive_columns,
        n_splits=n_splits,
        seed=seed,
        n_jobs=n_jobs,
    )
    _, base_info = compute_slice_metrics(
        X_train,
        y_train,
        baseline_oof_probs,
        threshold=threshold,
        slice_columns=sensitive_columns,
        min_slice_n=min_slice_n,
    )
    _, abl_info = compute_slice_metrics(
        X_train,
        y_train,
        ablated["oof_probs"],
        threshold=threshold,
        slice_columns=sensitive_columns,
        min_slice_n=min_slice_n,
    )
    abl_auc = float(ablated["summary"]["roc_auc_oof"])
    deltas: dict[str, Any] = {}
    for col in sensitive_columns:
        b_eo = base_info["group_summaries"].get(col, {}).get("equalized_odds_diff", 0.0)
        a_eo = abl_info["group_summaries"].get(col, {}).get("equalized_odds_diff", 0.0)
        deltas[col] = {
            "baseline_eo_diff": b_eo,
            "ablated_eo_diff": a_eo,
            "delta_eo_diff": round(a_eo - b_eo, 6),
        }
    return {
        "model": model_name,
        "dropped_sensitive_columns": sensitive_columns,
        "baseline_oof_roc_auc": round(baseline_auc, 6),
        "ablated_oof_roc_auc": round(abl_auc, 6),
        "delta_roc_auc": round(abl_auc - baseline_auc, 6),
        "sensitive_slice_deltas": deltas,
    }
