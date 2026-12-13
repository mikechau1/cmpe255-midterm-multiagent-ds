# Local Data Science Skills Index

All skills are strictly project-local (`./skills/<skill-name>/SKILL.md`) and enforced at runtime by `SkillRegistry`, `Agent.call_tool`, `CriteriaChecker`, and `AntiRewardHackingAuditor`.

| Skill | Stage | Agent | Version | Gates | SHA-256 (prefix) |
|---|---|---|---|---|---|
| [`anti-reward-hacking-audit`](./anti-reward-hacking-audit/SKILL.md) | `S08_pre_unseal_audit` | `AntiRewardHackingAuditor` | `1.0.0` | `G_NEG_CONTROL, G_IMPUTER_FINGERPRINT, G_STATIC_SCAN_CLEAN, G_NO_VAULT_ACCESS_YET` | `3ed98f627568` |
| [`data-acquisition-audit`](./data-acquisition-audit/SKILL.md) | `S01_acquire_audit` | `DataAuditor` | `1.0.0` | `G_CHECKSUMS, G_SCHEMA, G_LABEL_BINARY, G_DEDUP_DONE` | `4a6c8bdbd6cd` |
| [`ds-orchestration`](./ds-orchestration/SKILL.md) | `all` | `StageOrchestrator` | `1.0.0` | `G_STAGE_ORDER, G_CONFIG_HASH_PINNED` | `aaa2abd10634` |
| [`eda-visualization`](./eda-visualization/SKILL.md) | `S03_eda` | `EDAAgent` | `1.0.0` | `G_EDA_TRAIN_ONLY, G_FIGURES_PRESENT` | `a66c536861ab` |
| [`evaluation-calibration`](./evaluation-calibration/SKILL.md) | `S07_oof_eval` | `Evaluator` | `1.0.0` | `G_METRICS_COMPLETE, G_THRESHOLD_OOF, G_SELECTION_RULE, G_BEATS_DUMMY, G_SLICES_REPORTED, G_MIN_SLICE_N` | `5b2961e2b0e2` |
| [`experiment-memory-cbr`](./experiment-memory-cbr/SKILL.md) | `all` | `Planner` | `1.0.0` | `G_MEMORY_NO_TEST_LEAK` | `90b980975834` |
| [`fairness-slice-diagnostics`](./fairness-slice-diagnostics/SKILL.md) | `S07_oof_eval` | `Evaluator` | `1.0.0` | `G_SLICES_REPORTED, G_MIN_SLICE_N` | `b8b34e717927` |
| [`feature-pipeline`](./feature-pipeline/SKILL.md) | `S04_feature_pipeline` | `FeatureEngineer` | `1.0.0` | `G_PIPELINE_ONLY, G_NO_TARGET_IN_X, G_SINGLE_FEATURE_AUC` | `8f2aedca49e2` |
| [`honest-holdout`](./honest-holdout/SKILL.md) | `S09_holdout_unseal` | `HoldoutAgent` | `1.0.0` | `G_AUDIT_PASSED_BEFORE_UNSEAL, G_PRECOMMIT_HASH_MATCH, G_VAULT_SINGLE_READ, G_CV_TEST_GAP, G_IMPLAUSIBLE_SCORE` | `57a53e963c16` |
| [`leakage-safe-splitting`](./leakage-safe-splitting/SKILL.md) | `S02_split_seal` | `DataAuditor` | `1.0.0` | `G_SPLIT_STRATIFIED, G_DISJOINT_IDX, G_DISJOINT_ROWHASH, G_VAULT_SEALED` | `2857fbacaa45` |
| [`modeling-baselines-tuning`](./modeling-baselines-tuning/SKILL.md) | `S05_baselines` | `Modeler` | `1.0.0` | `G_BASELINES_PRESENT, G_TUNING_TRAIN_ONLY, G_BUDGET_RESPECTED` | `9602789c82c3` |
| [`reporting`](./reporting/SKILL.md) | `S10_report` | `Reporter` | `1.0.0` | `G_REPORT_NUMBERS_TRACEABLE, G_REPORT_SECTIONS` | `14e2fe2f2c31` |
| [`stage-reflection`](./stage-reflection/SKILL.md) | `all` | `StageReflector` | `1.0.0` | `G_REFLECTION_SCHEMA` | `7a159a04a8c7` |
