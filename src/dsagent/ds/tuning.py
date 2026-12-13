"""Seeded Optuna TPE inner-CV hyperparameter tuning strictly on TrainView."""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from dsagent.audit.leakage_checks import assert_pipeline_only
from dsagent.ds.models import build_model_pipeline
from dsagent.ds.split import TrainView

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _suggest_params(trial: optuna.Trial, model_name: str, compact: bool = False) -> dict[str, Any]:
    if model_name == "logistic_regression":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}
    if model_name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150 if compact else 200, 300 if compact else 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 12 if compact else 22),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        }
    if model_name == "hist_gradient_boosting":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.25, log=True),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63 if compact else 127),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.0, 10.0),
            "max_iter": trial.suggest_int("max_iter", 125, 250 if compact else 350, step=25),
        }
    if model_name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 300 if compact else 450, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.22, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63 if compact else 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
        }
    if model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 300 if compact else 450, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.22, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8 if compact else 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0),
        }
    raise ValueError(f"No search space for model: {model_name}")


def tune_model_optuna(
    model_name: str,
    train_view: TrainView,
    *,
    drop_features: list[str],
    n_trials: int,
    timeout_sec: int | None,
    inner_folds: int,
    inner_seed: int,
    seed: int,
    n_jobs: int = 1,
    compact: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run deterministic Optuna TPE search strictly inside inner CV folds on TrainView."""
    X_tr, y_tr = train_view.copy_xy()
    skf = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=inner_seed)
    splits = list(skf.split(X_tr, y_tr))

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=max(2, min(5, n_trials // 2)))
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.set_user_attr("train_sha256", train_view.train_data_sha256)
    study.set_user_attr("model_name", model_name)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, model_name, compact=compact)
        fold_aucs: list[float] = []
        for fold_idx, (tr_i, va_i) in enumerate(splits):
            pipe = build_model_pipeline(
                model_name,
                X_tr,
                seed=seed + fold_idx,
                params=params,
                drop_features=drop_features,
                n_jobs=n_jobs,
            )
            assert_pipeline_only(pipe)
            pipe.fit(X_tr.iloc[tr_i], y_tr.iloc[tr_i])
            prob = pipe.predict_proba(X_tr.iloc[va_i])[:, 1]
            auc = float(roc_auc_score(y_tr.iloc[va_i], prob))
            fold_aucs.append(auc)
            trial.report(float(np.mean(fold_aucs)), step=fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_aucs))

    study.optimize(objective, n_trials=n_trials, timeout=timeout_sec, show_progress_bar=False)

    trial_rows: list[dict[str, Any]] = []
    for t in study.trials:
        trial_rows.append(
            {
                "model": model_name,
                "trial_number": t.number,
                "state": t.state.name,
                "value_inner_roc_auc": round(float(t.value), 6) if t.value is not None else np.nan,
                "params_json": str(dict(sorted(t.params.items()))),
                "train_sha256": study.user_attrs["train_sha256"],
            }
        )

    best_params = dict(study.best_params)
    meta = {
        "model": model_name,
        "train_sha256": study.user_attrs["train_sha256"],
        "n_trials_run": len(study.trials),
        "best_inner_roc_auc": round(float(study.best_value), 6),
        "best_params": best_params,
    }
    return best_params, trial_rows, meta
