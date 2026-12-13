---
name: evaluation-calibration
description: Compute outer stratified OOF multi-metric evaluation, nested OOF probability calibration, OOF-only threshold selection, 1-SE model selection, and error/importance analysis.
version: 1.0.0
stage: S07_oof_eval
agent: Evaluator
requires_skills: [modeling-baselines-tuning, fairness-slice-diagnostics]
allowed_tools: [eval.cv_oof, calib.compare, threshold.from_oof, eval.select_model, eval.error_analysis, eval.perm_importance, fairness.slice_metrics, fairness.ablation]
forbidden:
  - id: threshold_from_non_oof
    rule: "threshold.source != 'oof'"
inputs:
  - {name: best_params, path: artifacts/tables/best_params.json, required: true}
outputs:
  - {name: metrics_oof, path: artifacts/tables/metrics_oof.csv}
  - {name: selection, path: artifacts/tables/selection.json}
  - {name: calibration_oof, path: artifacts/tables/calibration_oof.json}
  - {name: slices_oof, path: artifacts/tables/slices_oof.csv}
  - {name: fig_roc_pr_oof, path: reports/figures/12_roc_pr_oof.png}
gates:
  - {id: G_METRICS_COMPLETE, severity: BLOCK}
  - {id: G_THRESHOLD_OOF, severity: BLOCK}
  - {id: G_SELECTION_RULE, severity: BLOCK}
  - {id: G_BEATS_DUMMY, severity: BLOCK, params: {min_margin: 0.05}}
  - {id: G_SLICES_REPORTED, severity: BLOCK}
  - {id: G_MIN_SLICE_N, severity: WARN}
max_retries: 1
references: [references/metric_definitions.md]
---

## Purpose
Evaluate every baseline and tuned model across all 9 pre-registered metrics using 5-fold outer OOF predictions (post-tuning), select the winning model via the pre-registered 1-SE parsimony rule, compare probability calibration methods via 5-fold OOF Brier score, derive the decision threshold strictly from OOF predictions, and run error, permutation importance, and fairness slice diagnostics.

## Procedure
1. Compute outer stratified OOF probabilities and fold-wise mean ± std across all 9 metrics for all baselines and tuned models.
2. Apply the pre-registered `one_se_simplest` rule on primary metric `roc_auc` using `complexity_order`.
3. Compare uncalibrated (`none`), `sigmoid`, and `isotonic` calibration using 5-fold OOF Brier score (with inner calibration folds); select the best-calibrated variant.
4. Derive the classification threshold via `threshold.from_oof` maximizing OOF F1 (also recording Youden's J) and hash the OOF prediction vector.
5. Generate OOF reliability, threshold, ROC/PR, model comparison, confusion matrix, permutation importance, and fairness slice figures plus sensitive-attribute OOF ablation.

## Rules
- Never evaluate on hold-out data during `S07_oof_eval`.
- Report all 9 pre-registered metrics without cherry-picking.

## Anti-Reward-Hacking Constraints
- `Threshold` can only be constructed by `threshold.from_oof` with `source="oof"` and a verifiable `oof_pred_sha256`.
- Model selection strictly obeys pre-registered `one_se_simplest` rule.

## Inputs
- `TrainView` and `artifacts/tables/best_params.json`.

## Outputs
- `artifacts/tables/metrics_oof.csv`, `selection.json`, `calibration_oof.json`, `error_profile_oof.csv`, `perm_importance_oof.csv`, `slices_oof.csv`, `fairness_ablation_oof.json`, and figures `10_*` through `16_*`.

## Verification Gates
- `G_METRICS_COMPLETE` (BLOCK): all 9 pre-registered metrics present.
- `G_THRESHOLD_OOF` (BLOCK): threshold has `source == "oof"` and valid `oof_pred_sha256`.
- `G_SELECTION_RULE` (BLOCK): selection adheres to pre-registered rule.
- `G_BEATS_DUMMY` (BLOCK): selected model OOF ROC-AUC exceeds Dummy by > 0.05.

## Failure Handling
If any metric or plot fails, inspect logs and retry once; if `G_BEATS_DUMMY` fails, halt for modeling investigation.
