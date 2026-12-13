# Data Leakage & Reward-Hacking Taxonomy

| Failure Mode | Example | Mechanical Defense |
|---|---|---|
| Pre-split preprocessing leakage | Fitting `StandardScaler` or `SimpleImputer` on `train + test` | `S02` split-first + `HoldoutVault` + `G_IMPUTER_FINGERPRINT` (I6) |
| Target encoding outside CV | Encoding `native-country` on full train before CV folds | `G_PIPELINE_ONLY` (I5) + `G_NEG_CONTROL` shuffled-label AUC check (I10) |
| Duplicate record leakage | Identical rows landing in both train and test | `dedupe_exact` in `S01` + `G_DISJOINT_ROWHASH` (I2) |
| Test-set peeking / repeated evaluation | Iterating models/features after checking test AUC | Single-read `HoldoutVault` (I3) + `sys.addaudithook` (I4) + `holdout_ledger.jsonl` (I14) |
| Threshold shopping on test | Sweeping classification threshold on test probabilities | Immutable `Threshold(source="oof")` + `oof_pred_sha256` (I7) |
| Post-hoc metric / model switching | Changing primary metric or pipeline after seeing hold-out | Pre-registered `config_sha256` (I9) + `precommit.json` SHA-256 lock (I8) |
| Target proxy feature | Including target-derived column in `X` | `G_NO_TARGET_IN_X` + `G_SINGLE_FEATURE_AUC` (I11) |
| Memory-mediated test leakage | Writing test scores into CBR cases reused for tuning | `G_MEMORY_NO_TEST_LEAK` strips `holdout_*` before planning |
