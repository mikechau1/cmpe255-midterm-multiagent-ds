---
name: honest-holdout
description: Unseal the sealed hold-out exactly once after audit and precommitment, score the frozen pipeline without refitting, and issue HoldoutCertificate.
version: 1.0.0
stage: S09_holdout_unseal
agent: HoldoutAgent
requires_skills: [leakage-safe-splitting, anti-reward-hacking-audit]
allowed_tools: [vault.unseal, eval.score_frozen, fairness.slice_metrics, cert.issue]
forbidden:
  - id: refit_after_unseal
    pattern: "\\.fit\\("
    scope: stage_module
  - id: threshold_from_test
    rule: "threshold.source != 'oof'"
inputs:
  - {name: precommit, path: artifacts/precommit.json, required: true}
  - {name: final_pipeline, path: artifacts/models/final_pipeline.joblib, required: true}
outputs:
  - {name: certificate, path: artifacts/holdout_certificate.json}
  - {name: metrics_test, path: artifacts/tables/metrics_test.csv}
  - {name: slices_test, path: artifacts/tables/slices_test.csv}
gates:
  - {id: G_AUDIT_PASSED_BEFORE_UNSEAL, severity: BLOCK}
  - {id: G_PRECOMMIT_HASH_MATCH, severity: BLOCK}
  - {id: G_VAULT_SINGLE_READ, severity: BLOCK}
  - {id: G_CV_TEST_GAP, severity: WARN, params: {abs_tol: 0.02, k_std: 3}}
  - {id: G_IMPLAUSIBLE_SCORE, severity: WARN, params: {auc_max: 0.95}}
max_retries: 0
references: []
---

## Purpose
Perform the single, honest, auditable hold-out evaluation of the precommitted frozen pipeline using the OOF-derived threshold, compute test metrics and slice diagnostics, append to the cross-run hold-out ledger, and issue `holdout_certificate.json`.

## Procedure
1. Verify `S08_pre_unseal_audit` passed and re-hash `artifacts/models/final_pipeline.joblib` against `artifacts/precommit.json`.
2. Unseal `HoldoutVault` once using the orchestrator-minted `HoldoutAccessToken` (atomically incrementing `read_count` to `1`).
3. Score the frozen pipeline via `predict_proba` at the precommitted OOF threshold, render test ROC/PR and reliability figures, and compute test subgroup slices from that single in-memory read.
4. Append the unseal event to `artifacts/holdout_ledger.jsonl` and issue `artifacts/holdout_certificate.json` including CV-vs-test generalization gap and any warnings.

## Rules
- `S09_holdout_unseal` has `max_retries: 0` and can never trigger retries or return to training stages.
- Zero `.fit()` calls or threshold modifications are allowed in `HoldoutAgent`.

## Anti-Reward-Hacking Constraints
- `HoldoutVault` raises `HoldoutAlreadyConsumedError` on any second read attempt.
- `G_CV_TEST_GAP` and `G_IMPLAUSIBLE_SCORE` emit reported warnings rather than optimization signals.

## Inputs
- `artifacts/precommit.json`, `artifacts/models/final_pipeline.joblib`, `HoldoutAccessToken`.

## Outputs
- `artifacts/holdout_certificate.json`
- `artifacts/tables/metrics_test.csv`
- `artifacts/tables/slices_test.csv`
- `reports/figures/17_reliability_test.png`, `reports/figures/18_roc_pr_test.png`

## Verification Gates
- `G_AUDIT_PASSED_BEFORE_UNSEAL` (BLOCK): S08 verdict was `PASS`.
- `G_PRECOMMIT_HASH_MATCH` (BLOCK): pipeline SHA-256 matches `precommit.json`.
- `G_VAULT_SINGLE_READ` (BLOCK): `vault_state.read_count == 1`.
- `G_CV_TEST_GAP` (WARN): `|AUC_cv - AUC_test| <= max(0.02, 3 * std_cv)`.
- `G_IMPLAUSIBLE_SCORE` (WARN): `test_roc_auc <= 0.95`.

## Failure Handling
If any BLOCK check fails before unsealing, halt without opening the vault so `read_count` remains `0`.
