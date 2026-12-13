---
name: feature-pipeline
description: Build leakage-safe ColumnTransformer and sklearn Pipeline specifications for linear and tree model families and screen features for univariate target leakage.
version: 1.0.0
stage: S04_feature_pipeline
agent: FeatureEngineer
requires_skills: [eda-visualization]
allowed_tools: [features.build_preprocessor, features.single_feature_screen]
forbidden:
  - id: raw_fit_transform_outside_pipeline
    pattern: "\\.fit_transform\\("
    scope: stage_module
inputs:
  - {name: eda_summary, path: artifacts/tables/eda_summary.json, required: true}
outputs:
  - {name: feature_spec, path: artifacts/tables/feature_spec.json}
  - {name: single_feature_screen, path: artifacts/tables/single_feature_screen.csv}
gates:
  - {id: G_PIPELINE_ONLY, severity: BLOCK}
  - {id: G_NO_TARGET_IN_X, severity: BLOCK}
  - {id: G_SINGLE_FEATURE_AUC, severity: BLOCK, params: {warn_max: 0.90, block_max: 0.98}}
max_retries: 2
references: [references/columntransformer_patterns.md]
---

## Purpose
Construct deterministic, fold-safe `ColumnTransformer` preprocessing specs (`linear` and `tree` variants) wrapped inside `sklearn.pipeline.Pipeline`, drop EDA-justified redundant/weight columns (`education`, `fnlwgt`), and run an in-fold univariate leakage screen across all features.

## Procedure
1. Drop `education` (1:1 redundant with `education-num`) and `fnlwgt` (census sampling weight, MI ≈ 0) based on `S03_eda` findings.
2. Build unfitted `linear` (`SimpleImputer` + `StandardScaler`, `log1p` + nonzero indicator for capital features, `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005)`) and `tree` (`OrdinalEncoder` with explicit unknown/missing handling) `ColumnTransformer` factories.
3. Run in-fold univariate ROC-AUC screening on `TrainView` for every retained feature to catch target proxies.
4. Persist `artifacts/tables/feature_spec.json` and `artifacts/tables/single_feature_screen.csv`.

## Rules
- Every stateful transformer (imputation, scaling, encoding) must live inside a `ColumnTransformer` inside a `Pipeline`.
- Unknown categories at inference/validation time must never crash or leak validation categories into fit.

## Anti-Reward-Hacking Constraints
- Target column must never appear in feature matrix `X`.
- Any single feature with in-fold univariate ROC-AUC > 0.98 triggers BLOCK; > 0.90 emits WARN.

## Inputs
- `TrainView` and `artifacts/tables/eda_summary.json`.

## Outputs
- `artifacts/tables/feature_spec.json`: column partition, dropped columns, and pipeline blueprints.
- `artifacts/tables/single_feature_screen.csv`: per-feature in-fold univariate AUC table.

## Verification Gates
- `G_PIPELINE_ONLY` (BLOCK): all candidate preprocessors pass `assert_pipeline_only`.
- `G_NO_TARGET_IN_X` (BLOCK): no target column names exist in `X`.
- `G_SINGLE_FEATURE_AUC` (BLOCK): max univariate in-fold AUC <= 0.98.

## Failure Handling
If a leakage-suspect feature triggers `G_SINGLE_FEATURE_AUC`, `StageReflector` may propose dropping the suspect column and retrying `S04_feature_pipeline` within `max_retries`.
