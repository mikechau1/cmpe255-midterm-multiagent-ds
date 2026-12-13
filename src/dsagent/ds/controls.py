"""Negative-control shuffled-label check and permutation test (Invariant I10)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, permutation_test_score
from sklearn.pipeline import Pipeline

from dsagent.audit.leakage_checks import assert_pipeline_only
from dsagent.ds.models import build_model_pipeline


def run_shuffled_label_control(
    pipeline_factory: Callable[[int], Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_repeats: int = 3,
    n_splits: int = 5,
    seed: int = 255,
) -> dict[str, Any]:
    """Permute labels across n_repeats seeds and run the exact same CV pipeline; AUC must stay ~0.50."""
    y_arr = np.asarray(y_train, dtype=int)
    repeat_aucs: list[float] = []

    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + rep)
        y_shuf = pd.Series(rng.permutation(y_arr), index=y_train.index)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep)
        oof = np.zeros(len(y_shuf), dtype=float)
        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_shuf)):
            pipe = pipeline_factory(seed + rep * 10 + fold_idx)
            assert_pipeline_only(pipe)
            pipe.fit(X_train.iloc[tr_idx], y_shuf.iloc[tr_idx])
            oof[va_idx] = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
        repeat_aucs.append(round(float(roc_auc_score(y_shuf, oof)), 6))

    return {
        "n_repeats": n_repeats,
        "repeat_aucs": repeat_aucs,
        "shuffled_mean_auc": round(float(np.mean(repeat_aucs)), 6),
        "shuffled_std_auc": round(float(np.std(repeat_aucs)), 6),
    }


def run_lr_permutation_test(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    drop_features: list[str],
    n_permutations: int = 30,
    n_splits: int = 3,
    seed: int = 255,
) -> dict[str, Any]:
    """Run sklearn permutation_test_score on the LR pipeline to confirm real signal p < 0.05."""
    # Subsample up to 6000 stratified rows if large so 30 permutations run fast and cleanly
    if len(X_train) > 6000:
        from sklearn.model_selection import train_test_split

        X_sub, _, y_sub, _ = train_test_split(
            X_train, y_train, train_size=6000, stratify=y_train, random_state=seed
        )
        X_sub = X_sub.reset_index(drop=True)
        y_sub = y_sub.reset_index(drop=True)
    else:
        X_sub, y_sub = X_train, y_train

    pipe = build_model_pipeline(
        "logistic_regression",
        X_sub,
        seed=seed,
        drop_features=drop_features,
        n_jobs=1,
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    score, perm_scores, pvalue = permutation_test_score(
        pipe,
        X_sub,
        y_sub,
        scoring="roc_auc",
        cv=cv,
        n_permutations=n_permutations,
        random_state=seed,
        n_jobs=1,
    )
    return {
        "real_lr_auc": round(float(score), 6),
        "perm_mean_auc": round(float(np.mean(perm_scores)), 6),
        "perm_std_auc": round(float(np.std(perm_scores)), 6),
        "permutation_pvalue": round(float(pvalue), 6),
        "n_permutations": n_permutations,
    }
