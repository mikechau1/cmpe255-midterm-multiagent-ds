"""Outer-CV OOF multi-metric evaluation, 1-SE model selection, error analysis, and permutation importance."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from dsagent.audit.leakage_checks import assert_pipeline_only
from dsagent.ds.models import build_model_pipeline


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error across n_bins uniform bins in [0, 1]."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_t[mask].mean())
            conf = float(y_p[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_binary_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute all 9 pre-registered binary classification metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    yhat = (yp >= threshold).astype(int)

    has_both = len(np.unique(yt)) == 2
    return {
        "roc_auc": round(float(roc_auc_score(yt, yp)) if has_both else 0.5, 6),
        "pr_auc": round(float(average_precision_score(yt, yp)) if has_both else float(yt.mean()), 6),
        "f1": round(float(f1_score(yt, yhat, zero_division=0)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(yt, yhat)), 6),
        "accuracy": round(float(accuracy_score(yt, yhat)), 6),
        "mcc": round(float(matthews_corrcoef(yt, yhat)), 6),
        "log_loss": round(float(log_loss(yt, yp, labels=[0, 1])), 6),
        "brier_score": round(float(brier_score_loss(yt, yp)), 6),
        "ece": round(float(compute_ece(yt, yp, n_bins=15)), 6),
    }


def evaluate_model_outer_cv(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    params: dict[str, Any] | None = None,
    drop_features: list[str] | None = None,
    exclude_columns: list[str] | None = None,
    n_splits: int = 5,
    seed: int = 255,
    n_jobs: int = 1,
    compute_perm_importance: bool = False,
) -> dict[str, Any]:
    """Run outer stratified K-fold CV strictly on TrainView, returning OOF probs & fold metrics."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(y_train), dtype=float)
    fold_metrics: list[dict[str, float]] = []
    perm_importances: list[np.ndarray] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train)):
        pipe = build_model_pipeline(
            model_name,
            X_train,
            seed=seed + fold_idx,
            params=params,
            drop_features=drop_features,
            exclude_columns=exclude_columns,
            n_jobs=n_jobs,
        )
        assert_pipeline_only(pipe)
        pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        probs = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
        oof_probs[va_idx] = probs
        fold_metrics.append(compute_binary_metrics(y_train.iloc[va_idx], probs, threshold=0.5))

        if compute_perm_importance:
            perm = permutation_importance(
                pipe,
                X_train.iloc[va_idx],
                y_train.iloc[va_idx],
                scoring="roc_auc",
                n_repeats=5,
                random_state=seed + fold_idx,
                n_jobs=1,
            )
            perm_importances.append(perm.importances_mean)

    metric_keys = list(fold_metrics[0].keys())
    summary: dict[str, Any] = {"model": model_name}
    for k in metric_keys:
        vals = [fm[k] for fm in fold_metrics]
        summary[f"{k}_mean"] = round(float(np.mean(vals)), 6)
        summary[f"{k}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6)

    pooled = compute_binary_metrics(y_train, oof_probs, threshold=0.5)
    for k, v in pooled.items():
        summary[f"{k}_oof"] = v

    perm_df = None
    if perm_importances:
        mat = np.vstack(perm_importances)
        perm_df = (
            pd.DataFrame(
                {
                    "feature": list(X_train.columns),
                    "importance_mean": mat.mean(axis=0),
                    "importance_std": mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros(mat.shape[1]),
                }
            )
            .sort_values("importance_mean", ascending=False)
            .reset_index(drop=True)
        )

    return {
        "model": model_name,
        "summary": summary,
        "fold_metrics": fold_metrics,
        "oof_probs": oof_probs,
        "perm_importance": perm_df,
    }


def select_model_one_se(
    metrics_rows: list[dict[str, Any]],
    *,
    primary_metric: str,
    complexity_order: list[str],
    n_folds: int,
    rule: str = "one_se_simplest",
) -> dict[str, Any]:
    """Select winning model via pre-registered 1-SE parsimony rule."""
    # Exclude dummy baselines from winner eligibility unless nothing else exists
    candidates = [r for r in metrics_rows if not r["model"].startswith("dummy_")]
    if not candidates:
        candidates = list(metrics_rows)

    mean_key = f"{primary_metric}_mean"
    std_key = f"{primary_metric}_std"

    best = max(candidates, key=lambda r: float(r[mean_key]))
    best_mean = float(best[mean_key])
    best_se = float(best[std_key]) / max(np.sqrt(n_folds), 1.0)
    cutoff = best_mean - best_se

    if rule == "one_se_simplest":
        eligible = [r for r in candidates if float(r[mean_key]) >= cutoff]
        order_map = {m: i for i, m in enumerate(complexity_order)}
        chosen = min(eligible, key=lambda r: order_map.get(r["model"], 999))
    else:
        eligible = [best]
        chosen = best

    return {
        "selected_model": chosen["model"],
        "rule": rule,
        "primary_metric": primary_metric,
        "best_model": best["model"],
        "best_mean": round(best_mean, 6),
        "best_se": round(best_se, 6),
        "one_se_cutoff": round(cutoff, 6),
        "eligible_models": [r["model"] for r in eligible],
        "selected_mean": round(float(chosen[mean_key]), 6),
        "selected_std": round(float(chosen[std_key]), 6),
    }


def compute_error_profile(
    X_eval: pd.DataFrame,
    y_true: pd.Series,
    y_prob: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """Summarize numeric feature means across TP, TN, FP, FN buckets."""
    yt = np.asarray(y_true, dtype=int)
    yp = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    buckets = np.where(
        (yt == 1) & (yp == 1),
        "TP",
        np.where(
            (yt == 0) & (yp == 0),
            "TN",
            np.where((yt == 0) & (yp == 1), "FP", "FN"),
        ),
    )
    df = X_eval.copy()
    df["bucket"] = buckets
    df["pred_prob"] = y_prob
    num_cols = [
        c
        for c in ["age", "education-num", "hours-per-week", "capital-gain", "capital-loss", "pred_prob"]
        if c in df.columns
    ]
    rows = []
    for b in ["TP", "TN", "FP", "FN"]:
        sub = df[df["bucket"] == b]
        row: dict[str, Any] = {"bucket": b, "count": int(len(sub))}
        for c in num_cols:
            row[f"mean_{c}"] = round(float(sub[c].mean()), 4) if len(sub) > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
