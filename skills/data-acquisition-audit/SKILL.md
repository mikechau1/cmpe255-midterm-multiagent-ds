---
name: data-acquisition-audit
description: Deterministically load raw dataset files, verify SHA-256 checksums, apply allowlisted stateless parsing, remove exact duplicates, and audit schema.
version: 1.0.0
stage: S01_acquire_audit
agent: DataAuditor
requires_skills: [ds-orchestration]
allowed_tools: [data.load, data.profile]
forbidden:
  - id: network_fetch_at_runtime
    pattern: "urlopen|fetch_openml"
    scope: stage_module
inputs:
  - {name: raw_data, path: data/raw/adult.data, required: true}
  - {name: raw_test, path: data/raw/adult.test, required: true}
  - {name: checksums, path: data/raw/checksums.sha256, required: true}
outputs:
  - {name: data_audit, path: artifacts/tables/data_audit.json}
gates:
  - {id: G_CHECKSUMS, severity: BLOCK}
  - {id: G_SCHEMA, severity: BLOCK}
  - {id: G_LABEL_BINARY, severity: BLOCK}
  - {id: G_DEDUP_DONE, severity: BLOCK}
max_retries: 1
references: [references/adult_schema.md]
---

## Purpose
Load the UCI Adult Income dataset strictly from committed local raw files with cryptographic integrity checks, apply only row-wise stateless normalization, remove exact duplicate rows to prevent split leakage, and produce an initial dataset audit.

## Procedure
1. Verify SHA-256 checksums of `adult.data`, `adult.test`, and `adult.names` against `data/raw/checksums.sha256`.
2. Parse and pool raw records using allowlisted stateless row-wise operations (`strip`, `na_map`, `label_map`, `dedupe_exact`).
3. Profile column types, missingness rates, duplicate counts, and binary class distribution without fitting any statistics for modeling.
4. Persist `artifacts/tables/data_audit.json` and record canonical `data_hash`.

## Rules
- Never touch the network during runtime execution.
- Only stateless row-level parsing from the allowlist is permitted prior to `S02_split_seal`.
- Exact duplicates must be dropped deterministically (`keep="first"`) before splitting.

## Anti-Reward-Hacking Constraints
- Zero imputation, scaling, encoding, or outlier clipping before train/test splitting.
- Removing exact duplicates prevents identical rows from appearing in both train and hold-out splits.

## Inputs
- `data/raw/adult.data`, `data/raw/adult.test`, `data/raw/adult.names`, `data/raw/checksums.sha256`.

## Outputs
- `artifacts/tables/data_audit.json`: schema summary, row counts, duplicate count, missingness inventory, and `data_hash`.

## Verification Gates
- `G_CHECKSUMS` (BLOCK): raw files match pinned SHA-256 checksums.
- `G_SCHEMA` (BLOCK): all 14 expected features and binary target column exist with valid dtypes.
- `G_LABEL_BINARY` (BLOCK): target contains strictly `{0, 1}`.
- `G_DEDUP_DONE` (BLOCK): zero exact duplicate rows remain after deduplication.

## Failure Handling
If checksums fail or schema mismatches, halt immediately with `DataIntegrityError` so corrupted or unverified data never enters modeling.
