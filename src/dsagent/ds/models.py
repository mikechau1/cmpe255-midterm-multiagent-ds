"""Deterministic sklearn Pipeline model factories for baselines and strong tabular models."""

from __future__ import annotations

from typing import Any

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from dsagent.audit.leakage_checks import assert_pipeline_only
from dsagent.ds.features import make_preprocessor, select_feature_columns

PREPROCESSOR_KIND: dict[str, str] = {
    "dummy_prior": "linear",
    "dummy_stratified": "linear",
    "logistic_regression": "linear",
    "random_forest": "tree",
    "hist_gradient_boosting": "tree",
    "lightgbm": "tree",
    "xgboost": "tree",
}


def build_model_pipeline(
    model_name: str,
    X_sample: pd.DataFrame,
    *,
    seed: int = 255,
    params: dict[str, Any] | None = None,
    drop_features: list[str] | None = None,
    exclude_columns: list[str] | None = None,
    n_jobs: int = 1,
) -> Pipeline:
    """Build an unfitted deterministic Pipeline starting with ColumnTransformer."""
    p = dict(params or {})
    kind = PREPROCESSOR_KIND[model_name]
    prep = make_preprocessor(
        kind,  # type: ignore[arg-type]
        X_sample,
        drop_features=drop_features,
        exclude_columns=exclude_columns,
    )

    if model_name == "dummy_prior":
        est = DummyClassifier(strategy="prior")
    elif model_name == "dummy_stratified":
        est = DummyClassifier(strategy="stratified", random_state=seed)
    elif model_name == "logistic_regression":
        est = LogisticRegression(
            C=float(p.get("C", 1.0)),
            max_iter=2000,
            solver="lbfgs",
            random_state=seed,
        )
    elif model_name == "random_forest":
        est = RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 300)),
            max_depth=p.get("max_depth", 14),
            min_samples_leaf=int(p.get("min_samples_leaf", 4)),
            max_features=p.get("max_features", "sqrt"),
            random_state=seed,
            n_jobs=n_jobs,
        )
    elif model_name == "hist_gradient_boosting":
        core_num, cap_num, cat_cols = select_feature_columns(
            X_sample, drop_features=drop_features, exclude_columns=exclude_columns
        )
        n_num = len(core_num) + len(cap_num)
        cat_indices = list(range(n_num, n_num + len(cat_cols))) if cat_cols else None
        est = HistGradientBoostingClassifier(
            learning_rate=float(p.get("learning_rate", 0.08)),
            max_leaf_nodes=int(p.get("max_leaf_nodes", 31)),
            min_samples_leaf=int(p.get("min_samples_leaf", 25)),
            l2_regularization=float(p.get("l2_regularization", 1.0)),
            max_iter=int(p.get("max_iter", 250)),
            categorical_features=cat_indices,
            random_state=seed,
        )
    elif model_name == "lightgbm":
        est = LGBMClassifier(
            n_estimators=int(p.get("n_estimators", 300)),
            learning_rate=float(p.get("learning_rate", 0.06)),
            num_leaves=int(p.get("num_leaves", 31)),
            min_child_samples=int(p.get("min_child_samples", 25)),
            subsample=float(p.get("subsample", 0.8)),
            subsample_freq=1,
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            deterministic=True,
            force_col_wise=True,
            n_jobs=n_jobs,
            random_state=seed,
            verbose=-1,
        )
    elif model_name == "xgboost":
        est = XGBClassifier(
            n_estimators=int(p.get("n_estimators", 300)),
            learning_rate=float(p.get("learning_rate", 0.06)),
            max_depth=int(p.get("max_depth", 6)),
            min_child_weight=float(p.get("min_child_weight", 3.0)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=n_jobs,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    pipe = Pipeline([("prep", prep), ("clf", est)])
    assert_pipeline_only(pipe)
    return pipe
