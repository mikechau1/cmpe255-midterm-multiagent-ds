---
name: modeling-baselines-tuning
description: Establish Dummy and Logistic Regression baselines before running bounded inner-CV Optuna tuning across linear, forest, and gradient-boosted Pipeline families.
version: 1.0.0
stage: S05_baselines
agent: Modeler
requires_skills: [feature-pipeline]
allowed_tools: [models.train_baselines, tuning.optuna_search]
forbidden:
  - id: tune_on_test
    pattern: "holdout|X_test|y_test"
    scope: stage_module
inputs:
  - {name: feature_spec, path: artifacts/tables/feature_spec.json, required: true}
outputs:
  - {name: baselines_oof, path: artifacts/tables/baselines_oof.csv}
  - {name: tuning_trials, path: artifacts/tables/tuning_trials.csv}
  - {name: best_params, path: artifacts/tables/best_params.json}
gates:
  - {id: G_BASELINES_PRESENT, severity: BLOCK}
  - {id: G_TUNING_TRAIN_ONLY, severity: BLOCK}
  - {id: G_BUDGET_RESPECTED, severity: BLOCK}
max_retries: 2
references: [references/search_spaces.md]
---

## Purpose
Benchmark naive and interpretable baselines (`DummyClassifier(prior)`, `DummyClassifier(stratified)`, `LogisticRegression`) prior to hyperparameter tuning, then tune candidate model families using seeded `TPESampler` Optuna strictly inside inner stratified cross-validation on `TrainView`.

## Procedure
1. In `S05_baselines`, evaluate `dummy_prior`, `dummy_stratified`, and default `logistic_regression` via outer stratified CV on `TrainView` and save `artifacts/tables/baselines_oof.csv`.
2. In `S06_tuning`, run seeded Optuna TPE studies with `MedianPruner` over inner `StratifiedKFold` folds strictly on `TrainView`, tagging each study's `user_attrs` with `train_sha256`.
3. Enforce fixed trial count and wall-time budgets from `configs/experiment.yaml`.
4. Persist `artifacts/tables/tuning_trials.csv` and `artifacts/tables/best_params.json`.

## Rules
- Every model evaluated during baselines and tuning must be constructed as an unfitted `Pipeline` passing `assert_pipeline_only`.
- Deterministic settings (`n_jobs=1`, fixed seeds, LightGBM `deterministic=True, force_col_wise=True`, XGBoost `tree_method="hist"`) must be applied.

## Anti-Reward-Hacking Constraints
- Never tune hyperparameters on the outer test hold-out or even peek at hold-out statistics.
- Trial budgets are pre-registered in `configs/experiment.yaml` and cannot be silently expanded.

## Inputs
- `TrainView` and `artifacts/tables/feature_spec.json`.

## Outputs
- `artifacts/tables/baselines_oof.csv`
- `artifacts/tables/tuning_trials.csv`
- `artifacts/tables/best_params.json`

## Verification Gates
- `G_BASELINES_PRESENT` (BLOCK): `dummy_prior`, `dummy_stratified`, and `logistic_regression` are all evaluated.
- `G_TUNING_TRAIN_ONLY` (BLOCK): every Optuna study's `train_sha256` matches `split_manifest.train_data_sha256`.
- `G_BUDGET_RESPECTED` (BLOCK): trial count per model <= `config.optuna_trials`.

## Failure Handling
If a study exceeds time budget or encounters numerical instability, load `references/search_spaces.md` compact bounds and retry up to `max_retries`.
