---
name: anti-reward-hacking-audit
description: Execute independent mechanical anti-leakage verification, shuffled-label negative control, permutation test, fit fingerprint check, static AST scan, and precommitment sealing.
version: 1.0.0
stage: S08_pre_unseal_audit
agent: AntiRewardHackingAuditor
requires_skills: [evaluation-calibration]
allowed_tools: [audit.run_invariants, audit.static_scan, audit.fit_fingerprint, controls.shuffled_label, controls.permutation_test, precommit.write, verify.artifacts]
forbidden:
  - id: access_vault_in_audit
    pattern: "vault\\.unseal|holdout\\.csv"
    scope: stage_module
inputs:
  - {name: selection, path: artifacts/tables/selection.json, required: true}
  - {name: split_manifest, path: artifacts/split_manifest.json, required: true}
outputs:
  - {name: final_pipeline, path: artifacts/models/final_pipeline.joblib}
  - {name: precommit, path: artifacts/precommit.json}
  - {name: neg_control, path: artifacts/tables/neg_control.json}
gates:
  - {id: G_NEG_CONTROL, severity: BLOCK, params: {auc_min: 0.45, auc_max: 0.55, p_max: 0.05}}
  - {id: G_IMPUTER_FINGERPRINT, severity: BLOCK}
  - {id: G_STATIC_SCAN_CLEAN, severity: BLOCK}
  - {id: G_NO_VAULT_ACCESS_YET, severity: BLOCK}
max_retries: 0
references: [references/leakage_taxonomy.md]
---

## Purpose
Serve as an independent veto before hold-out evaluation: verify zero leakage across code (AST scan), data splits, preprocessing fit fingerprints, vault state, and randomized-label negative controls, then seal `final_pipeline.joblib` and write cryptographic `precommit.json`.

## Procedure
1. Run AST static scan (`audit.static_scan`) over `src/dsagent/**` to confirm zero forbidden test/vault/raw-fit patterns.
2. Confirm `vault.read_count == 0` and zero runtime audit-hook violations.
3. Run `controls.shuffled_label` (permuted target over 3 seeds using the selected pipeline factory -> mean AUC must fall in `[0.45, 0.55]`) and `controls.permutation_test` (LR pipeline -> `p < 0.05`).
4. Fit the selected (and optionally calibrated) pipeline strictly on `TrainView`, run `audit.fit_fingerprint` to prove fitted imputer/scaler/encoder stats match `X_train`-only recomputation, serialize `artifacts/models/final_pipeline.joblib`, and write `artifacts/precommit.json` with SHA-256 hashes.

## Rules
- `AntiRewardHackingAuditor` never receives a `HoldoutAccessToken`.
- `S08_pre_unseal_audit` has `max_retries: 0`; any BLOCK violation halts execution immediately before hold-out unsealing.

## Anti-Reward-Hacking Constraints
- Shuffled-label negative control catches subtle in-memory preprocessing leakage (e.g., out-of-fold target encoding) that static scans alone might miss.
- Cryptographic `precommit.json` freezes model identity, serialized pipeline bytes, OOF threshold, metrics list, and config hash prior to `S09_holdout_unseal`.

## Inputs
- `TrainView`, `artifacts/tables/selection.json`, `artifacts/tables/calibration_oof.json`, `artifacts/split_manifest.json`.

## Outputs
- `artifacts/models/final_pipeline.joblib`
- `artifacts/precommit.json`
- `artifacts/tables/neg_control.json`

## Verification Gates
- `G_NEG_CONTROL` (BLOCK): shuffled-label mean AUC in `[0.45, 0.55]` and permutation test `p < 0.05`.
- `G_IMPUTER_FINGERPRINT` (BLOCK): fitted preprocessing stats match `X_train`-only clone.
- `G_STATIC_SCAN_CLEAN` (BLOCK): 0 AST leakage violations across `src/dsagent`.
- `G_NO_VAULT_ACCESS_YET` (BLOCK): `vault.read_count == 0`.

## Failure Handling
Any BLOCK gate failure sets verdict `FAIL`, writes `HALT.json`, and prevents `HoldoutAccessToken` minting so the hold-out vault remains permanently sealed.
