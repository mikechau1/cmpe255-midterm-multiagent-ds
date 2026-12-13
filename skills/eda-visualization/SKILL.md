---
name: eda-visualization
description: Conduct exploratory data analysis and generate 9 publication-quality matplotlib figures strictly on TrainView.
version: 1.0.0
stage: S03_eda
agent: EDAAgent
requires_skills: [leakage-safe-splitting]
allowed_tools: [eda.summary, eda.mutual_info, plots.eda]
forbidden:
  - id: eda_touches_vault
    pattern: "holdout\\.csv|vault"
    scope: stage_module
inputs:
  - {name: split_manifest, path: artifacts/split_manifest.json, required: true}
outputs:
  - {name: eda_summary, path: artifacts/tables/eda_summary.json}
  - {name: fig_target_balance, path: reports/figures/01_target_balance.png}
  - {name: fig_mutual_info, path: reports/figures/08_mutual_info.png}
gates:
  - {id: G_EDA_TRAIN_ONLY, severity: BLOCK}
  - {id: G_FIGURES_PRESENT, severity: BLOCK}
max_retries: 1
references: []
---

## Purpose
Explore distributions, missingness, feature redundancy, correlations, and mutual information strictly on `TrainView`, producing quantitative EDA tables and 9 clear matplotlib visualizations that directly inform feature engineering.

## Procedure
1. Verify `TrainView` hash matches `split_manifest.train_data_sha256`.
2. Compute missingness, numeric summaries, `education` vs `education-num` 1:1 redundancy check, and seeded `mutual_info_classif` on `TrainView`.
3. Render all 9 EDA figures (`01_target_balance.png` through `09_age_hours_hexbin.png`) using a consistent accessible color palette.
4. Save `artifacts/tables/eda_summary.json`.

## Rules
- Every plot and statistic must originate exclusively from `TrainView`.
- Use matplotlib only (no external seaborn dependency) with clear titles, axis labels, and legends.

## Anti-Reward-Hacking Constraints
- Hold-out data is sealed and never inspected during EDA, preventing human or agent peeking from biasing feature drops or transforms.

## Inputs
- `TrainView` (`X_train`, `y_train`) from `S02_split_seal`.

## Outputs
- `artifacts/tables/eda_summary.json`
- `reports/figures/01_target_balance.png` .. `09_age_hours_hexbin.png`

## Verification Gates
- `G_EDA_TRAIN_ONLY` (BLOCK): EDA input SHA-256 equals `split_manifest.train_data_sha256`.
- `G_FIGURES_PRESENT` (BLOCK): all 9 required PNG figures exist on disk.

## Failure Handling
If a figure fails to render, diagnose the matplotlib error, retry once, or halt if `TrainView` provenance fails.
