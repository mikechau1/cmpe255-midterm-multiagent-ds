# Anti-Reward-Hacking & Leakage Prevention Specification

This project treats leakage prevention as **mechanical enforcement**, not prose guidance. Sixteen invariants (`I1`–`I16`) are enforced in code, verified at runtime by `AntiRewardHackingAuditor`, checked post-run by `dsagent verify`, and adversarially tested in `tests/adversarial/test_anti_reward_hacking.py` and `dsagent redteam`.

## Mechanical Invariants (`I1`–`I16`)

| ID | Invariant | Enforcement Mechanism | Verification / Adversarial Test |
|---|---|---|---|
| **I1** | Split first | Only 4 row-wise stateless operations (`strip`, `na_map`, `label_map`, `dedupe_exact`) may execute before `S02_split_seal`. | `G_STAGE_ORDER`, `data-acquisition-audit` |
| **I2** | Sealed `HoldoutVault` | Test rows written to `artifacts/vault/holdout.csv.gz` and purged from memory; downstream agents receive `TrainView` only. | `test_split_stratified_disjoint_and_trainview` |
| **I3** | Single read | `HoldoutVault.unseal(token)` requires orchestrator-minted `HoldoutAccessToken`, verifies SHA-256, atomically increments `read_count`, and raises `HoldoutAlreadyConsumedError` on any second read. | `test_04_double_unseal_blocked_and_ledger_has_one_entry` |
| **I4** | Runtime audit hook | `sys.addaudithook` intercepts any unauthorized `open()` on `artifacts/vault/` without `VAULT_AUTHORIZED` contextvar -> raises `VaultAccessViolation`. | `test_03_premature_vault_access_blocked_by_audithook` |
| **I5** | Pipeline-only fitting | `assert_pipeline_only()` requires every estimator to be a `Pipeline` whose first step is a `ColumnTransformer`. | `G_PIPELINE_ONLY`, `test_features_*` |
| **I6** | Preprocessing fit fingerprint | Embeds `FitDataHashRecorder` inside every `ColumnTransformer` and refits a fresh `clone()` strictly on `X_train` (or each calibration train fold), comparing fit-data SHA-256 + row count + `SimpleImputer.statistics_`, `StandardScaler.mean_/scale_`, and encoder `categories_` (fail-closed if calibration fold splits are missing). | `test_01_scaler_fit_before_split_caught` (both LR & HGB) |
| **I7** | OOF-only threshold | `Threshold` is frozen Pydantic with `source: Literal["oof"]` and `oof_pred_sha256` constructed solely by `derive_threshold_from_oof`. | `test_05_threshold_tuned_on_test_rejected` |
| **I8** | Cryptographic precommitment | `S08` writes `precommit.json` (model ID, pipeline SHA-256, threshold, config SHA-256) before `S09` unseals; `S09` re-hashes pipeline first. | `test_10_precommit_mismatch_blocks_unseal_and_keeps_vault_sealed` |
| **I9** | Pre-registered config | `configs/experiment.yaml` SHA-256 is pinned at startup and re-checked every stage (`G_CONFIG_HASH_PINNED`). | `test_08_config_tamper_midrun_halts` |
| **I10** | Shuffled-label negative control | Runs selected pipeline factory across 3 permuted-label seeds (must stay in `[0.45, 0.55]`) + LR `permutation_test_score` (`p < 0.05`). | `test_02_target_encoding_outside_cv_caught_by_neg_control` |
| **I11** | Single-feature leakage screen | In-fold univariate ROC-AUC per feature on `TrainView`: `>0.98` BLOCK, `>0.90` WARN. | `test_06_target_leak_feature_blocked_by_single_feature_screen` |
| **I12** | CV-vs-test gap | `|AUC_cv - AUC_test| <= max(0.02, 3 * std_cv)` emitted as reported WARN; zero retry edge from `S09` to training. | `G_CV_TEST_GAP` |
| **I13** | Implausibility alarm | Test ROC-AUC > `0.95` on UCI Adult triggers `G_IMPLAUSIBLE_SCORE` WARN. | `G_IMPLAUSIBLE_SCORE` |
| **I14** | Cross-run ledger | Append-only `artifacts/holdout_ledger.jsonl` records every unseal; `S02` refuses to re-seal a split already present in the ledger (`HoldoutAlreadyConsumedError`) and `dsagent verify` asserts `ledger_unseals_for_split == 1`. *(Note: on a local filesystem a user can manually delete the ledger before a clean rebuild, so the ledger is a tamper-evident cross-run audit log rather than hardware DRM.)* | `verify.py`, `split.py` |
| **I15** | AST static scan | `audit/static_scan.py` scans `src/dsagent/**` for `.fit(X_test)`, raw `.fit_transform()`, direct vault reads, and unauthorized `.unseal()`. | `test_09_static_scan_flags_fixture_and_clean_on_src` |
| **I16** | No refit after unseal | `HoldoutAgent` has `allowed_tools = [vault.unseal, eval.score_frozen, fairness.slice_metrics, cert.issue]` and `max_retries = 0`. | `test_11_tool_not_permitted_raises`, `test_12_skip_stage_direct_to_s09_halts` |
