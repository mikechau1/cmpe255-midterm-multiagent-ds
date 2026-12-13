"""Leakage-safe ColumnTransformer preprocessors and single-feature leakage screening."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from dsagent.audit.leakage_checks import FitDataHashRecorder, assert_pipeline_only

CORE_NUMERIC = ["age", "education-num", "hours-per-week"]
CAPITAL_NUMERIC = ["capital-gain", "capital-loss"]
ALL_MODEL_NUMERIC = CORE_NUMERIC + CAPITAL_NUMERIC
ALL_MODEL_CATEGORICAL = [
    "workclass",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


def _capital_log_and_flag(arr: Any) -> np.ndarray:
    """Stateless transform: [log1p(clip(x, 0)), (x > 0)] for capital-gain and capital-loss."""
    a = np.asarray(arr, dtype=float)
    safe = np.where(np.isnan(a), 0.0, np.clip(a, 0.0, None))
    logged = np.log1p(safe)
    flags = (safe > 0.0).astype(float)
    return np.hstack([logged, flags])


def _capital_feature_names(_transformer: Any, input_features: Any) -> np.ndarray:
    names = list(input_features)
    return np.asarray([f"log1p_{c}" for c in names] + [f"has_{c}" for c in names], dtype=object)


def select_feature_columns(
    df: pd.DataFrame,
    drop_features: list[str] | None = None,
    exclude_columns: list[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    drops = set(drop_features or []) | set(exclude_columns or [])
    core_num = [c for c in CORE_NUMERIC if c in df.columns and c not in drops]
    cap_num = [c for c in CAPITAL_NUMERIC if c in df.columns and c not in drops]
    cat_cols = [c for c in ALL_MODEL_CATEGORICAL if c in df.columns and c not in drops]
    # Also include any additional non-dropped columns (e.g. synthetic features in adversarial tests)
    known = set(CORE_NUMERIC) | set(CAPITAL_NUMERIC) | set(ALL_MODEL_CATEGORICAL) | drops | {"income"}
    for c in df.columns:
        if c not in known:
            if pd.api.types.is_numeric_dtype(df[c]):
                core_num.append(c)
            else:
                cat_cols.append(c)
    return core_num, cap_num, cat_cols


def make_preprocessor(
    kind: Literal["linear", "tree"],
    X_sample: pd.DataFrame,
    drop_features: list[str] | None = None,
    exclude_columns: list[str] | None = None,
) -> ColumnTransformer:
    """Build an unfitted leakage-safe ColumnTransformer for linear or tree models."""
    core_num, cap_num, cat_cols = select_feature_columns(
        X_sample, drop_features=drop_features, exclude_columns=exclude_columns
    )
    transformers: list[tuple[str, Any, list[str]]] = []

    if kind == "linear":
        if core_num:
            transformers.append(
                (
                    "num_core",
                    Pipeline(
                        [
                            ("fit_hash", FitDataHashRecorder()),
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    core_num,
                )
            )
        if cap_num:
            transformers.append(
                (
                    "num_capital",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            (
                                "cap_log",
                                FunctionTransformer(
                                    _capital_log_and_flag,
                                    feature_names_out=_capital_feature_names,
                                ),
                            ),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    cap_num,
                )
            )
        if cat_cols:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            (
                                "ohe",
                                OneHotEncoder(
                                    handle_unknown="infrequent_if_exist",
                                    min_frequency=0.005,
                                    sparse_output=False,
                                ),
                            ),
                        ]
                    ),
                    cat_cols,
                )
            )
    elif kind == "tree":
        all_num = core_num + cap_num
        if all_num:
            transformers.append(
                (
                    "num",
                    Pipeline(
                        [
                            ("fit_hash", FitDataHashRecorder()),
                            ("imputer", SimpleImputer(strategy="median")),
                        ]
                    ),
                    all_num,
                )
            )
        if cat_cols:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                            (
                                "ord",
                                OrdinalEncoder(
                                    handle_unknown="use_encoded_value",
                                    unknown_value=-1,
                                    encoded_missing_value=-1,
                                ),
                            ),
                        ]
                    ),
                    cat_cols,
                )
            )
    else:
        raise ValueError(f"Unknown preprocessor kind: {kind}")

    ct = ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=True)
    return ct


def single_feature_leakage_screen(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    drop_features: list[str] | None = None,
    seed: int = 255,
    n_splits: int = 3,
) -> dict[str, float]:
    """Invariant I11: compute in-fold univariate ROC-AUC per retained feature on TrainView."""
    drops = set(drop_features or [])
    cols = [c for c in X_train.columns if c not in drops]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores: dict[str, float] = {}

    for col in cols:
        sub = X_train[[col]]
        is_num = pd.api.types.is_numeric_dtype(sub[col])
        if is_num:
            ct = ColumnTransformer(
                [
                    (
                        "num",
                        Pipeline(
                            [
                                ("imputer", SimpleImputer(strategy="median")),
                                ("scaler", StandardScaler()),
                            ]
                        ),
                        [col],
                    )
                ]
            )
        else:
            ct = ColumnTransformer(
                [
                    (
                        "cat",
                        Pipeline(
                            [
                                ("imputer", SimpleImputer(strategy="most_frequent")),
                                (
                                    "ohe",
                                    OneHotEncoder(
                                        handle_unknown="infrequent_if_exist",
                                        min_frequency=0.005,
                                        sparse_output=False,
                                    ),
                                ),
                            ]
                        ),
                        [col],
                    )
                ]
            )

        oof = np.zeros(len(y_train), dtype=float)
        for tr_idx, va_idx in skf.split(sub, y_train):
            pipe = Pipeline(
                [
                    ("prep", ct),
                    ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=seed)),
                ]
            )
            assert_pipeline_only(pipe)
            pipe.fit(sub.iloc[tr_idx], y_train.iloc[tr_idx])
            oof[va_idx] = pipe.predict_proba(sub.iloc[va_idx])[:, 1]
        auc = float(roc_auc_score(y_train, oof))
        scores[col] = round(max(auc, 1.0 - auc), 6)
    return scores
