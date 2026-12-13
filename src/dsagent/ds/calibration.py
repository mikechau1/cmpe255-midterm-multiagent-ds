"""Nested OOF probability calibration comparison (none, sigmoid, isotonic) and final refit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold

from dsagent.audit.leakage_checks import assert_pipeline_only
from dsagent.ds.evaluation import compute_binary_metrics
from dsagent.ds.models import build_model_pipeline


def compare_calibration_oof(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    params: dict[str, Any],
    drop_features: list[str],
    methods: list[str],
    outer_folds: int = 5,
    calib_folds: int = 5,
    seed: int = 255,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Evaluate uncalibrated, sigmoid, and isotonic calibration strictly via nested OOF on TrainView."""
    outer_skf = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    results: dict[str, dict[str, Any]] = {}
    oof_map: dict[str, np.ndarray] = {}

    for method in methods:
        oof = np.zeros(len(y_train), dtype=float)
        for fold_idx, (tr_idx, va_idx) in enumerate(outer_skf.split(X_train, y_train)):
            base_pipe = build_model_pipeline(
                model_name,
                X_train,
                seed=seed + fold_idx,
                params=params,
                drop_features=drop_features,
                n_jobs=n_jobs,
            )
            assert_pipeline_only(base_pipe)
            if method == "none":
                est: Any = base_pipe
            else:
                inner_cv = StratifiedKFold(
                    n_splits=calib_folds, shuffle=True, random_state=seed + 100 + fold_idx
                )
                est = CalibratedClassifierCV(estimator=base_pipe, method=method, cv=inner_cv)
            est.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            oof[va_idx] = est.predict_proba(X_train.iloc[va_idx])[:, 1]
        metrics = compute_binary_metrics(y_train, oof, threshold=0.5)
        results[method] = metrics
        oof_map[method] = oof

    best_method = min(methods, key=lambda m: float(results[m]["brier_score"]))
    return {
        "model": model_name,
        "selected_calibration": best_method,
        "selection_criterion": "lowest_oof_brier_score",
        "methods": results,
        "oof_probs_by_method": oof_map,
    }


def fit_final_estimator(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    params: dict[str, Any],
    drop_features: list[str],
    calibration_method: str,
    calib_folds: int = 5,
    seed: int = 255,
    n_jobs: int = 1,
) -> tuple[Any, list[tuple[np.ndarray, np.ndarray]] | None]:
    """Fit the final frozen estimator strictly on TrainView, returning optional calibration CV splits."""
    base_pipe = build_model_pipeline(
        model_name,
        X_train,
        seed=seed,
        params=params,
        drop_features=drop_features,
        n_jobs=n_jobs,
    )
    assert_pipeline_only(base_pipe)
    if calibration_method == "none":
        base_pipe.fit(X_train, y_train)
        return base_pipe, None

    skf = StratifiedKFold(n_splits=calib_folds, shuffle=True, random_state=seed + 500)
    splits = list(skf.split(X_train, y_train))
    cal = CalibratedClassifierCV(estimator=base_pipe, method=calibration_method, cv=splits)
    cal.fit(X_train, y_train)
    assert_pipeline_only(cal)
    return cal, splits
