"""Mechanical leakage checks: pipeline enforcement, fit-data hashing, and fit fingerprinting."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


class PipelineContractError(ValueError):
    """Raised when an estimator violates the Pipeline + ColumnTransformer invariant (I5)."""


class FitDataHashRecorder(BaseEstimator, TransformerMixin):
    """Pass-through sklearn transformer that records a SHA-256 fingerprint & row count of fit data.

    Embedded inside every ColumnTransformer so verify_fit_fingerprint() catches ANY train+holdout
    fit across BOTH linear and tree models (even when integer medians/category sets stay identical).
    """

    def fit(self, X: Any, y: Any = None) -> "FitDataHashRecorder":
        arr = np.asarray(X, dtype=float)
        self.fit_n_rows_ = int(arr.shape[0])
        self.fit_n_cols_ = int(arr.shape[1]) if arr.ndim > 1 else 1
        rounded = np.nan_to_num(np.round(arr, 6), nan=-999999.0)
        self.fit_data_sha256_ = hashlib.sha256(np.ascontiguousarray(rounded).tobytes()).hexdigest()
        return self

    def transform(self, X: Any) -> Any:
        return X

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(self.fit_n_cols_)], dtype=object)
        return np.asarray(list(input_features), dtype=object)


def unwrap_pipeline(estimator: Any) -> Pipeline:
    """Extract underlying Pipeline from a Pipeline or CalibratedClassifierCV."""
    if isinstance(estimator, Pipeline):
        return estimator
    if isinstance(estimator, CalibratedClassifierCV):
        if hasattr(estimator, "calibrated_classifiers_") and estimator.calibrated_classifiers_:
            inner = estimator.calibrated_classifiers_[0].estimator
            if isinstance(inner, Pipeline):
                return inner
        if isinstance(getattr(estimator, "estimator", None), Pipeline):
            return estimator.estimator
    raise PipelineContractError(
        f"Expected sklearn Pipeline (or CalibratedClassifierCV wrapping Pipeline), got {type(estimator).__name__}"
    )


def assert_pipeline_only(estimator: Any) -> None:
    """Invariant I5: every trained/evaluated model must be a Pipeline starting with ColumnTransformer."""
    pipe = unwrap_pipeline(estimator)
    if not pipe.steps:
        raise PipelineContractError("Pipeline has no steps")
    first_name, first_step = pipe.steps[0]
    if not isinstance(first_step, ColumnTransformer):
        raise PipelineContractError(
            f"Pipeline first step '{first_name}' must be ColumnTransformer, got {type(first_step).__name__}"
        )


def _walk_transformers(est: Any, prefix: str = "") -> list[tuple[str, Any]]:
    found: list[tuple[str, Any]] = []
    if isinstance(est, ColumnTransformer):
        for name, trans, _cols in est.transformers_:
            if trans in ("drop", "passthrough"):
                continue
            found.extend(_walk_transformers(trans, f"{prefix}{name}."))
    elif isinstance(est, Pipeline):
        for name, step in est.steps:
            found.extend(_walk_transformers(step, f"{prefix}{name}."))
    else:
        found.append((prefix.rstrip("."), est))
    return found


def verify_fit_fingerprint(
    fitted_estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Invariant I6: refit a fresh clone of the preprocessor on X_train alone and compare fit-data hashes + stats."""
    if isinstance(fitted_estimator, CalibratedClassifierCV):
        assert_pipeline_only(fitted_estimator)
        cal_list = getattr(fitted_estimator, "calibrated_classifiers_", [])
        if cv_splits is None or len(cv_splits) != len(cal_list) or len(cal_list) == 0:
            # Fail closed when exact calibration fold splits are not supplied
            return {
                "passed": False,
                "mode": "calibrated_cv_missing_splits",
                "checked_components": [],
                "mismatches": ["Calibration fold splits required to verify CalibratedClassifierCV fit fingerprint"],
            }
        checked: list[str] = []
        mismatches: list[str] = []
        for fold_idx, (cal_clf, (tr_idx, _)) in enumerate(zip(cal_list, cv_splits)):
            res = verify_fit_fingerprint(
                cal_clf.estimator, X_train.iloc[tr_idx], y_train.iloc[tr_idx]
            )
            checked.extend([f"fold{fold_idx}.{c}" for c in res["checked_components"]])
            mismatches.extend([f"fold{fold_idx}.{m}" for m in res["mismatches"]])
        return {
            "passed": len(mismatches) == 0 and len(checked) > 0,
            "mode": "calibrated_cv_exact_fold_refit",
            "checked_components": checked,
            "mismatches": mismatches,
        }

    pipe = unwrap_pipeline(fitted_estimator)
    assert_pipeline_only(pipe)
    fitted_ct: ColumnTransformer = pipe.steps[0][1]
    fresh_ct: ColumnTransformer = clone(fitted_ct)
    fresh_ct.fit(X_train, y_train)

    fitted_parts = dict(_walk_transformers(fitted_ct))
    fresh_parts = dict(_walk_transformers(fresh_ct))

    mismatches: list[str] = []
    checked: list[str] = []

    for key, f_obj in fitted_parts.items():
        if key not in fresh_parts:
            mismatches.append(f"Missing component in fresh clone: {key}")
            continue
        r_obj = fresh_parts[key]
        if isinstance(f_obj, FitDataHashRecorder) and isinstance(r_obj, FitDataHashRecorder):
            checked.append(f"{key}:FitDataHashRecorder")
            if f_obj.fit_n_rows_ != r_obj.fit_n_rows_ or f_obj.fit_data_sha256_ != r_obj.fit_data_sha256_:
                mismatches.append(
                    f"{key}.fit_data_sha256_ mismatch (fitted_rows={f_obj.fit_n_rows_}, "
                    f"expected_train_rows={r_obj.fit_n_rows_})"
                )
        elif isinstance(f_obj, SimpleImputer) and isinstance(r_obj, SimpleImputer):
            checked.append(f"{key}:SimpleImputer")
            if f_obj.statistics_.dtype.kind in "fiu":
                if not np.allclose(
                    f_obj.statistics_.astype(float),
                    r_obj.statistics_.astype(float),
                    rtol=1e-6,
                    atol=1e-8,
                    equal_nan=True,
                ):
                    mismatches.append(f"{key}.statistics_ mismatch (numeric)")
            else:
                if list(f_obj.statistics_) != list(r_obj.statistics_):
                    mismatches.append(f"{key}.statistics_ mismatch (categorical)")
        elif isinstance(f_obj, StandardScaler) and isinstance(r_obj, StandardScaler):
            checked.append(f"{key}:StandardScaler")
            if not (
                np.allclose(f_obj.mean_, r_obj.mean_, rtol=1e-6, atol=1e-8)
                and np.allclose(f_obj.scale_, r_obj.scale_, rtol=1e-6, atol=1e-8)
            ):
                mismatches.append(f"{key}.mean_/scale_ mismatch")
        elif isinstance(f_obj, (OneHotEncoder, OrdinalEncoder)) and type(f_obj) is type(r_obj):
            checked.append(f"{key}:{type(f_obj).__name__}")
            if len(f_obj.categories_) != len(r_obj.categories_):
                mismatches.append(f"{key}.categories_ length mismatch")
            else:
                for idx, (c1, c2) in enumerate(zip(f_obj.categories_, r_obj.categories_)):
                    if list(c1) != list(c2):
                        mismatches.append(f"{key}.categories_[{idx}] mismatch")

    return {
        "passed": len(mismatches) == 0 and len(checked) > 0,
        "mode": "exact_train_refit_with_data_hash",
        "checked_components": checked,
        "mismatches": mismatches,
    }
