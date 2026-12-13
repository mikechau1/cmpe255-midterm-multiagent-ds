---
name: leakage-safe-splitting
description: Create a deterministic stratified train/hold-out split before any fitting, seal the hold-out into HoldoutVault, and expose only TrainView downstream.
version: 1.0.0
stage: S02_split_seal
agent: DataAuditor
requires_skills: [data-acquisition-audit]
allowed_tools: [split.make, vault.seal]
forbidden:
  - id: expose_test_downstream
    rule: "test_in_train_view"
inputs:
  - {name: data_audit, path: artifacts/tables/data_audit.json, required: true}
outputs:
  - {name: split_manifest, path: artifacts/split_manifest.json}
  - {name: vault_state, path: artifacts/vault/vault_state.json}
gates:
  - {id: G_SPLIT_STRATIFIED, severity: BLOCK, params: {max_diff: 0.005}}
  - {id: G_DISJOINT_IDX, severity: BLOCK}
  - {id: G_DISJOINT_ROWHASH, severity: BLOCK}
  - {id: G_VAULT_SEALED, severity: BLOCK}
max_retries: 0
references: [references/stateless_allowlist.md]
---

## Purpose
Partition the deduplicated dataset into a stratified 80/20 train/hold-out split using the pre-registered random seed, cryptographically hash both splits, seal the hold-out rows into `HoldoutVault`, and return only `TrainView` to all downstream agents.

## Procedure
1. Perform `train_test_split(test_size=config.test_size, stratify=y, random_state=config.seed)` on the deduplicated DataFrame.
2. Verify exact index disjointness and zero row-content SHA-256 overlap between train and test.
3. Seal test rows to `artifacts/vault/holdout.csv.gz`, record `vault_state.json` (`read_count=0`), activate the `sys.addaudithook` vault guard, and discard test rows from memory.
4. Persist `artifacts/split_manifest.json` containing index hashes, test file hash, train hash, and class balance metrics.

## Rules
- Splitting is the very first stateful operation in the workflow.
- Downstream stages (`S03`–`S08`) receive `TrainView` exclusively and have no reference to test indices or test rows.

## Anti-Reward-Hacking Constraints
- Stratification class-rate discrepancy must stay strictly below 0.5 percentage points.
- Zero row-hash overlap guarantees no duplicate records leak across the train/hold-out boundary.
- `HoldoutVault` cannot be read without a single-use `HoldoutAccessToken` minted only after `S08_pre_unseal_audit` PASS.

## Inputs
- Canonical deduplicated DataFrame from `S01_acquire_audit`.

## Outputs
- `artifacts/split_manifest.json`: cryptographic split manifest.
- `artifacts/vault/holdout.csv.gz` and `artifacts/vault/vault_state.json`: sealed hold-out vault.

## Verification Gates
- `G_SPLIT_STRATIFIED` (BLOCK): `|pos_rate_train - pos_rate_test| < 0.005`.
- `G_DISJOINT_IDX` (BLOCK): zero index overlap.
- `G_DISJOINT_ROWHASH` (BLOCK): zero row-content SHA-256 overlap.
- `G_VAULT_SEALED` (BLOCK): vault file exists with `read_count == 0`.

## Failure Handling
Any split overlap or sealing failure immediately halts execution; `S02_split_seal` never retries with alternate seeds to prevent split shopping.
