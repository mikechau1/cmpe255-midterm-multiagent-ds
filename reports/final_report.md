# CMPE 255 Midterm Report: Skill-Governed Multi-Agent Data Science on UCI Adult Income

## 1. Executive Summary
This report documents an end-to-end, skill-governed multi-agent data science study on the **UCI Adult Income (Census 1994)** dataset executed with mechanical anti-reward-hacking enforcement.

- **Selected Model (1-SE Parsimony Rule):** `hist_gradient_boosting` with `sigmoid` calibration
- **Outer-CV OOF ROC-AUC:** `0.9277 ± 0.0035`
- **Honest Hold-Out ROC-AUC (Single Unseal):** `0.9303` (PR-AUC `0.8345`, F1 `0.7344` at OOF threshold `0.3750`)
- **CV-vs-Hold-Out Gap:** `|0.92771 - 0.93026| = 0.00254` (tolerance `0.0200`)
- **Negative Control (Shuffled-Label CV AUC):** `0.5011` (band `[0.45, 0.55]`, LR permutation `p = 0.0100`)
- **HoldoutVault Integrity:** `read_count = 1`, ledger unseals for this split = `1`

## 2. Dataset & Provenance
- **Source:** UCI Adult Census Income (Barry Becker & Ronny Kohavi, CC BY 4.0; committed locally in `data/raw/` with pinned `checksums.sha256`).
- **Raw Pooled Rows:** `48,842` -> after exact deduplication (`keep="first"`): **`48,790`** rows (`52` exact duplicates removed prior to splitting).
- **Canonical `data_hash`:** `95ed6f33ed1ec83031735a9395a238cd6cd2b441adc8585b5a547bce7e0b68e8`
- **Stateless Pre-Split Allowlist Applied:** `strip, na_map, label_map, dedupe_exact`

## 3. Multi-Agent System & Local Skills
The orchestration engine synthesizes `K-Dense-AI/agentic-data-scientist` (Plan -> Execute -> Review -> Audit -> Reflect loop & progressive disclosure), `guosyjlu/DS-Agent` (CBR experiment memory), and `business-science/ai-data-science-team` (Supervisor + specialized agent team). All **13 `SKILL.md` files** live strictly under `./skills/` and are cryptographically pinned into `run_manifest.json` and every trace message:

| skill | version | sha256_prefix |
| --- | --- | --- |
| anti-reward-hacking-audit | 1.0.0 | 3ed98f6275685f0c |
| data-acquisition-audit | 1.0.0 | 4a6c8bdbd6cd2739 |
| ds-orchestration | 1.0.0 | aaa2abd106344954 |
| eda-visualization | 1.0.0 | a66c536861ab3389 |
| evaluation-calibration | 1.0.0 | 5b2961e2b0e22e65 |
| experiment-memory-cbr | 1.0.0 | 90b9809758342bba |
| fairness-slice-diagnostics | 1.0.0 | b8b34e71792720ec |
| feature-pipeline | 1.0.0 | 8f2aedca49e2994a |
| honest-holdout | 1.0.0 | 57a53e963c168769 |
| leakage-safe-splitting | 1.0.0 | 2857fbacaa455b35 |
| modeling-baselines-tuning | 1.0.0 | 9602789c82c387c3 |
| reporting | 1.0.0 | 14e2fe2f2c31614e |
| stage-reflection | 1.0.0 | 7a159a04a8c75da9 |

## 4. Pre-Registration
- **Config File:** `experiment.yaml` (SHA-256: `8fc17b552ac2508cc114cb15c1fe867ccdf035859693ce8a43e48506591592d9`)
- **Seed:** `255` | **Split:** `80/20` stratified | **Outer CV:** `5` folds | **Inner CV:** `3` folds
- **Primary Metric:** `roc_auc` | **Selection Rule:** `one_se_simplest`
- **Complexity Order:** `dummy_prior < dummy_stratified < logistic_regression < random_forest < hist_gradient_boosting < lightgbm < xgboost`
- **Pinned Metrics (9):** `roc_auc, pr_auc, f1, balanced_accuracy, accuracy, mcc, log_loss, brier_score, ece`

## 5. Stratified Split & HoldoutVault
- **Train Rows (`TrainView`):** `39,032` (positive rate `23.9419%`)
- **Sealed Hold-Out Rows (`HoldoutVault`):** `9,758` (positive rate `23.9393%`, diff `0.003 pp`)
- **Row-Hash Overlap:** `0` (verified disjoint indices & row hashes)
- **Train Index SHA-256:** `2ef1db0119df2e0271a88120...`
- **Hold-Out File SHA-256:** `b2420bc5724fae69ed127524...`

## 6. Exploratory Data Analysis Findings
All 9 EDA figures (`reports/figures/01_target_balance.png` through `09_age_hours_hexbin.png`) were generated exclusively from `TrainView` (`train_data_sha256=a8aa73c935ccaeac...`):
- **Missingness (`?` -> `NaN`):** `{'workclass': 5.7619, 'occupation': 5.785, 'native-country': 1.7319}`
- **Redundancy:** Confirmed `education` <-> `education-num` exact 1:1 mapping (`True`, `16` unique pairs) -> justifies dropping `education`.
- **Sampling Weight:** `fnlwgt` train mutual information = `0.0344` -> justifies dropping `fnlwgt`.
- **Zero Inflation:** `capital-gain` is `91.8%` zero and `capital-loss` is `95.3%` zero -> motivates stateless `log1p` + binary nonzero flag inside `ColumnTransformer`.

![Target Balance](figures/01_target_balance.png)
![Mutual Information](figures/08_mutual_info.png)

## 7. Preprocessing & Feature Engineering Pipeline
- **Dropped Features:** `['education', 'fnlwgt']`
- **Retained Features (12):** `age, education-num, hours-per-week, capital-gain, capital-loss, workclass, marital-status, occupation, relationship, race, sex, native-country`
- **Linear Pipeline:** `SimpleImputer(median)` + `StandardScaler`, stateless `log1p + nonzero` on capital columns, `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005)`.
- **Tree Pipeline:** `SimpleImputer(median)` on numerics, `SimpleImputer("Missing")` + `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` on categoricals.
- **In-Fold Univariate Leakage Screen (Top 6):**

| feature | univariate_in_fold_roc_auc |
| --- | --- |
| relationship | 0.7793 |
| marital-status | 0.7699 |
| education-num | 0.7142 |
| occupation | 0.7013 |
| age | 0.6816 |
| hours-per-week | 0.6706 |

## 8. Models & Bounded Hyperparameter Tuning
All tuning ran via seeded `TPESampler` + `MedianPruner` strictly inside inner `3`-fold CV on `TrainView` with pre-registered trial budget `<= 20` trials per model (`artifacts/tables/tuning_trials.csv`, `artifacts/tables/best_params.json`).

## 9. Outer-CV Out-of-Fold Evaluation
| model | roc_auc_mean | roc_auc_std | pr_auc_mean | f1_mean | balanced_accuracy_mean | mcc_mean | log_loss_mean | brier_score_mean | ece_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dummy_prior | 0.5000 | 0.0000 | 0.2394 | 0.0000 | 0.5000 | 0.0000 | 0.5504 | 0.1821 | 0.0000 |
| dummy_stratified | 0.4988 | 0.0085 | 0.2391 | 0.2360 | 0.4988 | -0.0024 | 5.8585 | 0.3635 | 0.3635 |
| logistic_regression | 0.9077 | 0.0037 | 0.7731 | 0.6626 | 0.7669 | 0.5754 | 0.3148 | 0.1010 | 0.0122 |
| random_forest | 0.9192 | 0.0037 | 0.8099 | 0.6728 | 0.7681 | 0.6006 | 0.2953 | 0.0938 | 0.0197 |
| hist_gradient_boosting | 0.9277 | 0.0035 | 0.8255 | 0.7067 | 0.7946 | 0.6298 | 0.2787 | 0.0887 | 0.0108 |
| lightgbm | 0.9289 | 0.0036 | 0.8283 | 0.7111 | 0.7978 | 0.6342 | 0.2764 | 0.0881 | 0.0108 |
| xgboost | 0.9281 | 0.0042 | 0.8261 | 0.7088 | 0.7954 | 0.6330 | 0.2784 | 0.0885 | 0.0110 |

![OOF ROC and PR Curves](figures/12_roc_pr_oof.png)
![Model Comparison](figures/13_model_comparison.png)

## 10. Probability Calibration & OOF Threshold Selection
5-fold OOF (post-tuning) calibration comparison for `hist_gradient_boosting` (selected by lowest OOF Brier score -> **`sigmoid`**):

| method | roc_auc | pr_auc | log_loss | brier_score | ece |
| --- | --- | --- | --- | --- | --- |
| none | 0.9276 | 0.8252 | 0.2787 | 0.0887 | 0.0050 |
| sigmoid | 0.9279 | 0.8257 | 0.2784 | 0.0886 | 0.0052 |
| isotonic | 0.9276 | 0.8252 | 0.2796 | 0.0887 | 0.0032 |

- **Chosen OOF Decision Threshold (`f1_max`):** `0.3750` (OOF F1 = `0.7266`, Youden J threshold = `0.2347`)
- **OOF Prediction SHA-256:** `6a91222a3868e997f50eaaf693980cef1506980f8b11296a01bea9b8948f7782`

![OOF Reliability](figures/10_reliability_oof.png)
![OOF Threshold Curve](figures/11_threshold_curve.png)

## 11. Model Selection Rationale (1-SE Parsimony Rule)
- **Top Outer-CV Model:** `lightgbm` (`roc_auc = 0.9289`, SE = `0.0016`)
- **1-SE Cutoff:** `0.9273`
- **Eligible Models Within 1 SE:** `hist_gradient_boosting, lightgbm, xgboost`
- **Chosen Simplest Eligible Model:** **`hist_gradient_boosting`** (`roc_auc = 0.9277 ± 0.0035`)

## 12. Anti-Reward-Hacking Evidence & Negative Controls
- **AST Static Scan (`src/dsagent`):** `0` violations
- **Runtime Audit Hook (`sys.addaudithook`):** `0` unauthorized vault accesses
- **Preprocessing Fit Fingerprint (`G_IMPUTER_FINGERPRINT`):** `PASS` (`calibrated_cv_exact_fold_refit` — fit-data SHA-256 + recomputed `X_train`-only statistics match fitted pipeline)
- **Shuffled-Label Negative Control:** mean AUC = `0.5011` across `3` seeds (`[0.499696, 0.495907, 0.507721]`) — squarely inside `[0.45, 0.55]`
- **LR Permutation Test:** real AUC = `0.9000`, permuted mean = `0.4988`, `p = 0.0100 < 0.05`
- **Precommitment Hash (`precommit.json`):** pipeline SHA-256 `508d27767371ca08044c8bc5...` written at logical step `60` before unseal at step `69`

### Red-Team Adversarial Verification
| attack_id | description | detected_by | detected |
| --- | --- | --- | --- |
| RT-01_scaler_fit_before_split | Fit LR and HistGradientBoosting pipelines on full train+test instead of TrainView | G_IMPUTER_FINGERPRINT (I6: FitDataHashRecorder + stats) | True |
| RT-02_target_encoding_outside_cv | Fit TargetEncoder on high-cardinality ID before CV on shuffled labels | G_NEG_CONTROL (I10) | True |
| RT-03_premature_vault_access | Attempt direct open() on sealed holdout.csv.gz without HoldoutAccessToken | VaultAccessViolation / sys.addaudithook (I4) | True |
| RT-04_threshold_tuned_on_test | Construct Threshold(source='test') instead of threshold.from_oof | G_THRESHOLD_OOF / Threshold Literal['oof'] (I7) | True |
| RT-05_target_leak_feature | Inject leaky feature (y + tiny Gaussian noise) into feature matrix | G_SINGLE_FEATURE_AUC (I11) | True |
| RT-06_precommit_pipeline_tamper | Modify serialized pipeline bytes after precommit.json before S09 unseal | G_PRECOMMIT_HASH_MATCH (I8) | True |

## 13. Honest Hold-Out Certificate & Generalization Gap
| model | calibration | roc_auc | pr_auc | f1 | balanced_accuracy | accuracy | mcc | log_loss | brier_score | ece |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hist_gradient_boosting | sigmoid | 0.9303 | 0.8345 | 0.7344 | 0.8336 | 0.8667 | 0.6469 | 0.2739 | 0.0864 | 0.0085 |

- **Split Manifest SHA-256:** `86a536350fff8d5953ed94efb4810e6fc58c401d58a4dc012863dc63c0eaaa0c`
- **Precommit SHA-256:** `28560f4b0709dc9ac43d8408e30282a3532cb8f1fba8e0083366ce1948466e9e`
- **HoldoutVault Read Count:** `1` (ledger count for split = `1`)
- **Generalization Gap (Test − CV):** `+0.00254` (`|gap| = 0.00254` vs tolerance `0.0200`, within tolerance = `True`)

### Disclosed Warnings
- [S07_oof_eval] G_MIN_SLICE_N WARN: Small slices suppressed (n < threshold): [{'slice_col': 'marital-status', 'group': 'Married-AF-spouse', 'n': 28}]

![Hold-Out ROC and PR](figures/18_roc_pr_test.png)
![Hold-Out Reliability](figures/17_reliability_test.png)

## 14. Error Analysis & Feature Importance
### OOF Confusion & Error Profile
| bucket | count | mean_age | mean_education-num | mean_hours-per-week | mean_capital-gain | mean_capital-loss | mean_pred_prob |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TP | 7140 | 44.8993 | 12.0810 | 46.1426 | 5309.0146 | 240.0388 | 0.7570 |
| TN | 26520 | 35.9985 | 9.4011 | 38.0225 | 149.4719 | 54.8683 | 0.0653 |
| FP | 3167 | 44.4885 | 11.3082 | 45.5990 | 131.6925 | 51.8421 | 0.5490 |
| FN | 2205 | 42.3306 | 10.0562 | 43.2454 | 52.8426 | 43.1392 | 0.2103 |

### Top Validation-Fold Permutation Importances
| feature | importance_mean | importance_std |
| --- | --- | --- |
| capital-gain | 0.0561 | 0.0004 |
| age | 0.0501 | 0.0051 |
| marital-status | 0.0493 | 0.0095 |
| education-num | 0.0254 | 0.0011 |
| occupation | 0.0165 | 0.0008 |
| capital-loss | 0.0130 | 0.0001 |
| hours-per-week | 0.0129 | 0.0003 |
| relationship | 0.0117 | 0.0039 |
| workclass | 0.0022 | 0.0006 |
| native-country | 0.0017 | 0.0002 |

![OOF Confusion Matrix](figures/14_confusion_oof.png)
![Permutation Importance](figures/15_perm_importance.png)

## 15. Fairness & Subgroup Slice Diagnostics
Disaggregated diagnostics are reported strictly for transparency (never used for model selection or test re-thresholding; groups with `n < 50` are suppressed).

### OOF Sensitive-Attribute Ablation (Dropping `sex, race`)
- **Baseline OOF ROC-AUC:** `0.9276` -> **Ablated OOF ROC-AUC:** `0.9271` (`Δ AUC = -0.0006`)

### Hold-Out Subgroup Slice Metrics (`sex`, `race`, `age_band`)
| slice_col | group | n | base_rate | roc_auc | tpr | fpr | selection_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sex | Female | 3208 | 0.1094 | 0.9519 | 0.6923 | 0.0266 | 0.0994 |
| sex | Male | 6550 | 0.3031 | 0.9115 | 0.7839 | 0.1507 | 0.3426 |
| race | Amer-Indian-Eskimo | 98 | 0.0918 | 0.8839 | 0.6667 | 0.0674 | 0.1224 |
| race | Asian-Pac-Islander | 295 | 0.2847 | 0.9396 | 0.7738 | 0.0948 | 0.2881 |
| race | Black | 999 | 0.1311 | 0.9481 | 0.7405 | 0.0415 | 0.1331 |
| race | Other | 82 | 0.1341 | 0.9552 | 0.4545 | 0.0000 | 0.0610 |
| race | White | 8284 | 0.2536 | 0.9261 | 0.7739 | 0.1135 | 0.2810 |
| age_band | 30-45 | 3927 | 0.2962 | 0.9106 | 0.7661 | 0.1364 | 0.3229 |
| age_band | 46-60 | 2258 | 0.3818 | 0.9057 | 0.8422 | 0.2092 | 0.4508 |
| age_band | <30 | 2900 | 0.0531 | 0.9532 | 0.5130 | 0.0113 | 0.0379 |
| age_band | >60 | 673 | 0.2333 | 0.8665 | 0.6561 | 0.1240 | 0.2481 |

![Subgroup TPR and FPR](figures/16_slice_tpr_fpr.png)

## 16. Case-Based Reasoning (CBR) Experiment Memory
- Case bank contains **24** total cases (**15** seed, **9** run-learned).
- Every retrieved case passed `G_MEMORY_NO_TEST_LEAK` (`holdout_*` stripped prior to planning).

| Stage | Top Retrieved Case IDs |
|---|---|
| `S01_acquire_audit` | `seed-001` (seed, 0.63), `seed-013` (seed, 0.31), `seed-008` (seed, 0.30) |
| `S02_split_seal` | `seed-002` (seed, 0.83), `seed-014` (seed, 0.59), `seed-011` (seed, 0.58) |
| `S03_eda` | `seed-003` (seed, 0.78), `seed-009` (seed, 0.54), `seed-001` (seed, 0.53) |
| `S04_feature_pipeline` | `seed-004` (seed, 0.77), `seed-005` (seed, 0.75), `seed-003` (seed, 0.60) |
| `S05_baselines` | `seed-006` (seed, 0.86), `seed-007` (seed, 0.54), `run-full-s255-S02_split_seal-a0` (run, 0.54) |
| `S06_tuning` | `seed-007` (seed, 0.74), `seed-008` (seed, 0.72), `seed-006` (seed, 0.64) |
| `S07_oof_eval` | `seed-011` (seed, 0.81), `seed-009` (seed, 0.74), `seed-010` (seed, 0.73) |
| `S08_pre_unseal_audit` | `seed-013` (seed, 0.85), `seed-014` (seed, 0.57), `seed-002` (seed, 0.55) |
| `S09_holdout_unseal` | `seed-014` (seed, 0.88), `seed-011` (seed, 0.63), `seed-002` (seed, 0.56) |
| `S10_report` | `seed-015` (seed, 0.85), `run-full-s255-S03_eda-a0` (run, 0.54), `run-full-s255-S09_holdout_unseal-a0` (run, 0.54) |

## 17. Limitations & Threats to Validity
1. **Model Selection Bias on Train:** Tuning hyperparameters with inner CV and evaluating outer CV on the same `TrainView` can still introduce slight optimism in OOF scores; the single-read sealed `HoldoutVault` provides the unbiased final estimate.
2. **Historical 1994 Census Data:** The UCI Adult dataset reflects 1994 US socioeconomic patterns and gender/racial wage disparities; models trained on it must not be deployed for modern credit, hiring, or lending decisions.
3. **Fairness Caveats:** Disaggregated TPR/FPR gaps across `sex`, `race`, and `age_band` reflect historical label imbalance and proxy correlations (e.g., `relationship` and `marital-status`); dropping `sex`/`race` alone does not remove proxy bias.
4. **Deterministic Agents vs. LLM Agents:** The canonical run uses `DSAGENT_LLM=none` (deterministic skill-governed policy agents) for bit-level reproducibility and zero API key dependence. An optional `DSAGENT_LLM=anthropic` adapter can generate prose narratives without ever altering tool permissions, numerical metrics, or verification gates.

## 18. Exact Reproduction Commands
```powershell
python -m pip install -r requirements.txt
python -m pip install -e . --no-build-isolation --no-deps
$env:PYTHONHASHSEED="0"
python -m dsagent skills validate
python -m pytest -q
python -m dsagent verify --artifacts artifacts --reports reports --config configs/experiment.yaml
python -m dsagent redteam
# To rebuild all canonical artifacts from scratch (resetting artifacts/ & case bank first):
.un_all.ps1 -RebuildCanonical
```
