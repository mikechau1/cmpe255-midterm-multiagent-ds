---
name: fairness-slice-diagnostics
description: Compute subgroup performance metrics and demographic parity / equalized odds diagnostics across sex, race, age bands, and marital status.
version: 1.0.0
stage: S07_oof_eval
agent: Evaluator
requires_skills: [leakage-safe-splitting]
allowed_tools: [fairness.slice_metrics, fairness.ablation]
forbidden:
  - id: select_model_on_slices
    rule: "slice_used_for_selection"
inputs:
  - {name: split_manifest, path: artifacts/split_manifest.json, required: true}
outputs:
  - {name: slices_oof, path: artifacts/tables/slices_oof.csv}
  - {name: fig_slices, path: reports/figures/16_slice_tpr_fpr.png}
gates:
  - {id: G_SLICES_REPORTED, severity: BLOCK}
  - {id: G_MIN_SLICE_N, severity: WARN}
max_retries: 1
references: []
---

## Purpose
Measure disaggregated performance across demographic and socioeconomic slices (`sex`, `race`, `age_band`, `marital-status`) and quantify the OOF trade-off of excluding sensitive attributes (`sex`, `race`), strictly as diagnostic transparency.

## Procedure
1. Partition evaluation rows by `sex`, `race`, `age_band` (`<30`, `30-45`, `46-60`, `>60`), and `marital-status`.
2. For each subgroup with `n >= config.min_slice_n`, compute `n`, positive base rate, ROC-AUC, TPR, FPR, and selection rate; suppress and log subgroups with `n < min_slice_n`.
3. Compute demographic parity difference and equalized odds difference across valid slices.
4. On OOF (`S07_oof_eval`), run a diagnostic ablation dropping `sex` and `race` and log Δ ROC-AUC and Δ equalized odds difference.

## Rules
- Subgroups with fewer than `min_slice_n` rows are suppressed from metric reporting to avoid high-variance noise and recorded as WARN.
- Diagnostics are informational only and must never alter pre-registered model selection.

## Anti-Reward-Hacking Constraints
- Never post-hoc filter or re-threshold individual groups on the hold-out split.

## Inputs
- Evaluation DataFrame with original slice columns and predicted probabilities / binary predictions.

## Outputs
- `artifacts/tables/slices_oof.csv` (S07), `artifacts/tables/fairness_ablation_oof.json` (S07), `reports/figures/16_slice_tpr_fpr.png` (S07), and `artifacts/tables/slices_test.csv` (S09).

## Verification Gates
- `G_SLICES_REPORTED` (BLOCK): at least 3 slice groupings computed.
- `G_MIN_SLICE_N` (WARN): flags any subgroup suppressed for insufficient sample size.

## Failure Handling
Log missing slice columns and halt if primary sensitive attributes (`sex`, `race`) are unavailable.
