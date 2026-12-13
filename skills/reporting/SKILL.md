---
name: reporting
description: Render the comprehensive 18-section final report directly from verified JSON/CSV artifacts with zero hand-typed metrics and full warning disclosure.
version: 1.0.0
stage: S10_report
agent: Reporter
requires_skills: [honest-holdout]
allowed_tools: [report.render]
forbidden:
  - id: hand_typed_metrics
    rule: "untraced_report_metrics"
inputs:
  - {name: certificate, path: artifacts/holdout_certificate.json, required: true}
  - {name: metrics_oof, path: artifacts/tables/metrics_oof.csv, required: true}
  - {name: metrics_test, path: artifacts/tables/metrics_test.csv, required: true}
outputs:
  - {name: final_report, path: reports/final_report.md}
gates:
  - {id: G_REPORT_NUMBERS_TRACEABLE, severity: BLOCK}
  - {id: G_REPORT_SECTIONS, severity: BLOCK}
max_retries: 1
references: [references/report_template.md]
---

## Purpose
Synthesize all verified artifacts, cryptographic hashes, tables, figures, audit results, fairness diagnostics, CBR lessons, and limitations into `reports/final_report.md` with strict artifact traceability.

## Procedure
1. Load verified JSON and CSV artifacts (`run_manifest.json`, `split_manifest.json`, `eda_summary.json`, `metrics_oof.csv`, `metrics_test.csv`, `selection.json`, `calibration_oof.json`, `neg_control.json`, `holdout_certificate.json`, `slices_oof.csv`, `slices_test.csv`, `fairness_ablation_oof.json`, `redteam_report.json` if present, and CBR memory stats).
2. Populate all 18 mandatory sections from `references/report_template.md` using artifact-sourced values only.
3. Disclose every `WARN` gate, CV-vs-test gap, selection bias caveat, 1994 Census data limitations, and deterministic-vs-LLM architecture boundary.
4. Write `reports/final_report.md` and record the count of traced metrics for `G_REPORT_NUMBERS_TRACEABLE`.

## Rules
- Every quantitative metric in `reports/final_report.md` must come programmatically from an artifact file.
- All 18 required section headings must appear in order.

## Anti-Reward-Hacking Constraints
- Never suppress `WARN` gates, calibration gaps, or subgroup disparities.

## Inputs
- All stage artifacts under `artifacts/` and figures under `reports/figures/`.

## Outputs
- `reports/final_report.md`.

## Verification Gates
- `G_REPORT_NUMBERS_TRACEABLE` (BLOCK): zero unresolved placeholders and all reported numbers mapped to artifact keys.
- `G_REPORT_SECTIONS` (BLOCK): all 18 mandatory report sections present.

## Failure Handling
If a required source artifact is missing, halt rather than substituting estimated or placeholder numbers.
