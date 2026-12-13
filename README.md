# CMPE 255 Midterm — Skill-Governed Multi-Agent Data Science System (`dsagent`)

A reproducible, **skill-governed multi-agent data science system** executed end-to-end on the **UCI Adult Income (Census 1994)** dataset (`48,842` raw rows -> `48,790` deduplicated rows), built with **13 strictly project-local `SKILL.md` skills** (`./skills/*/SKILL.md`) and **16 mechanical anti-reward-hacking invariants** (zero leakage, `Pipeline`/`ColumnTransformer`, stratified split + single-read `HoldoutVault`, baselines + 9 metrics, shuffled-label negative controls, cryptographic precommitment, and honest single-pass hold-out evaluation).

## Canonical Run Results (Honest Single-Read Hold-Out)

| Metric / Audit Check | Result | Evidence Artifact |
|---|---|---|
| **Selected Model (1-SE Rule)** | `hist_gradient_boosting` + `sigmoid` calibration | [`artifacts/tables/selection.json`](artifacts/tables/selection.json) |
| **Outer 5-Fold OOF ROC-AUC** | `0.9277 ± 0.0035` (Dummy: `0.5000`, LR: `0.9077`) | [`artifacts/tables/metrics_oof.csv`](artifacts/tables/metrics_oof.csv) |
| **Honest Hold-Out ROC-AUC** | **`0.9303`** (`|CV - Test| = 0.00254 <= 0.0200`) | [`artifacts/holdout_certificate.json`](artifacts/holdout_certificate.json) |
| **Honest Hold-Out PR-AUC / F1 / Brier / ECE** | **`0.8345`** / **`0.7344`** / **`0.0864`** / **`0.0085`** | [`artifacts/tables/metrics_test.csv`](artifacts/tables/metrics_test.csv) |
| **OOF-Only Threshold (`f1_max`)** | `0.3750` (`source="oof"`, `oof_pred_sha256` & re-derivation verified) | [`artifacts/precommit.json`](artifacts/precommit.json) |
| **Shuffled-Label Negative Control** | `0.5011` (band `[0.45, 0.55]`, 99-perm LR `p = 0.0100`) | [`artifacts/tables/neg_control.json`](artifacts/tables/neg_control.json) |
| **HoldoutVault Integrity** | **`read_count = 1`**, **`ledger_unseals_for_split = 1`** | [`artifacts/vault/vault_state.json`](artifacts/vault/vault_state.json) |
| **Independent Verification (`dsagent verify`)** | **`19 / 19` checks PASSED**, `0` AST scan violations | [`artifacts/tables/final_verification.json`](artifacts/tables/final_verification.json) |
| **Adversarial Red-Team Suite (`dsagent redteam`)** | **`6 / 6` leakage attacks caught** | [`artifacts/redteam/redteam_report.json`](artifacts/redteam/redteam_report.json) |

## Video Demo, Final Report & Artifacts

- **YouTube Video Walkthrough:** [Watch the Demo on YouTube](https://youtu.be/tbRBi0QbwCA) (`https://youtu.be/tbRBi0QbwCA`)
- **Comprehensive 18-Section Final Report:** [`reports/final_report.md`](reports/final_report.md) (100% artifact-traced metrics + 18 matplotlib figures in [`reports/figures/`](reports/figures/))
- **Hold-Out Certificate & Trace:** [`artifacts/holdout_certificate.json`](artifacts/holdout_certificate.json) | [`artifacts/agent_trace.json`](artifacts/agent_trace.json) | [`artifacts/redteam/redteam_report.json`](artifacts/redteam/redteam_report.json)

## Architecture

![Multi-Agent Architecture](docs/img/architecture.png)

Agents run as **deterministic skill-governed policies** by default (`DSAGENT_LLM=none`, zero API keys required, bit-reproducible `trace_digest.txt`). An optional `DSAGENT_LLM=anthropic` adapter ([`src/dsagent/llm/anthropic_backend.py`](src/dsagent/llm/anthropic_backend.py)) can plug in for prose narratives, never for numerical metrics, tool permissions, or gate decisions.

See [`docs/architecture.md`](docs/architecture.md) for the full 11-stage DAG (`S01`–`S11`) and 7-step per-stage loop (Plan -> Execute -> Review -> Audit -> Reflect).

## Quickstart

```powershell
python -m pip install -r requirements.txt
python -m pip install -e . --no-build-isolation --no-deps
$env:PYTHONHASHSEED="0"

# Validate all 13 project-local SKILL.md files
python -m dsagent skills validate

# Run full pytest suite (unit + 12 adversarial anti-leakage + e2e smoke & determinism)
python -m pytest -q

# Verify committed artifacts, run tests, redteam & hygiene checks (preserves single-read ledger)
.\run_all.ps1

# Or rebuild all canonical artifacts cleanly from scratch
.\run_all.ps1 -RebuildCanonical
```

## Project-Local `SKILL.md` Library (`./skills/`)

All **13 `SKILL.md` skills** are strictly confined to `./skills/` (never installed to `~/.claude` or any global directory; enforced by `SkillLocationError` in [`src/dsagent/skills/registry.py`](src/dsagent/skills/registry.py)). See [`skills/README.md`](skills/README.md) and [`docs/skills_overview.md`](docs/skills_overview.md).

| Skill | Stage | Owning Agent | Key Enforcement Gates |
|---|---|---|---|
| [`ds-orchestration`](skills/ds-orchestration/SKILL.md) | all | `StageOrchestrator` | `G_STAGE_ORDER`, `G_CONFIG_HASH_PINNED` |
| [`data-acquisition-audit`](skills/data-acquisition-audit/SKILL.md) | `S01` | `DataAuditor` | `G_CHECKSUMS`, `G_SCHEMA`, `G_LABEL_BINARY`, `G_DEDUP_DONE` |
| [`leakage-safe-splitting`](skills/leakage-safe-splitting/SKILL.md) | `S02` | `DataAuditor` | `G_SPLIT_STRATIFIED`, `G_DISJOINT_IDX`, `G_DISJOINT_ROWHASH`, `G_VAULT_SEALED` |
| [`eda-visualization`](skills/eda-visualization/SKILL.md) | `S03` | `EDAAgent` | `G_EDA_TRAIN_ONLY`, `G_FIGURES_PRESENT` |
| [`feature-pipeline`](skills/feature-pipeline/SKILL.md) | `S04` | `FeatureEngineer` | `G_PIPELINE_ONLY`, `G_NO_TARGET_IN_X`, `G_SINGLE_FEATURE_AUC` |
| [`modeling-baselines-tuning`](skills/modeling-baselines-tuning/SKILL.md) | `S05`, `S06` | `Modeler` | `G_BASELINES_PRESENT`, `G_TUNING_TRAIN_ONLY`, `G_BUDGET_RESPECTED` |
| [`evaluation-calibration`](skills/evaluation-calibration/SKILL.md) | `S07` | `Evaluator` | `G_METRICS_COMPLETE`, `G_THRESHOLD_OOF`, `G_SELECTION_RULE`, `G_BEATS_DUMMY` |
| [`fairness-slice-diagnostics`](skills/fairness-slice-diagnostics/SKILL.md) | `S07`, `S09` | `Evaluator`, `HoldoutAgent` | `G_SLICES_REPORTED`, `G_MIN_SLICE_N` |
| [`anti-reward-hacking-audit`](skills/anti-reward-hacking-audit/SKILL.md) | `S08`, `S11` | `AntiRewardHackingAuditor` | `G_NEG_CONTROL`, `G_IMPUTER_FINGERPRINT`, `G_STATIC_SCAN_CLEAN`, `G_NO_VAULT_ACCESS_YET` |
| [`honest-holdout`](skills/honest-holdout/SKILL.md) | `S09` | `HoldoutAgent` | `G_AUDIT_PASSED_BEFORE_UNSEAL`, `G_PRECOMMIT_HASH_MATCH`, `G_VAULT_SINGLE_READ`, `G_CV_TEST_GAP`, `G_IMPLAUSIBLE_SCORE` |
| [`experiment-memory-cbr`](skills/experiment-memory-cbr/SKILL.md) | all | `Planner` | `G_MEMORY_NO_TEST_LEAK` |
| [`stage-reflection`](skills/stage-reflection/SKILL.md) | all | `StageReflector` | `G_REFLECTION_SCHEMA` |
| [`reporting`](skills/reporting/SKILL.md) | `S10` | `Reporter` | `G_REPORT_NUMBERS_TRACEABLE`, `G_REPORT_SECTIONS` |

## Anti-Reward-Hacking Guarantees

Full specification in [`docs/anti_reward_hacking.md`](docs/anti_reward_hacking.md). Every defense is backed by automated adversarial tests in [`tests/adversarial/test_anti_reward_hacking.py`](tests/adversarial/test_anti_reward_hacking.py):

- **No pre-split leakage (I1, I2, I6):** Only 4 stateless row ops before `S02`; `TrainView` isolates train rows; `G_IMPUTER_FINGERPRINT` embeds `FitDataHashRecorder` inside every `ColumnTransformer` and refits a fresh clone on `X_train`, catching train+holdout fits on both linear and tree models (`HistGradientBoosting`, `LightGBM`, etc.).
- **No test peeking or repeated evaluation (I3, I4, I8, I14, I16):** Sealed `HoldoutVault` protected by `sys.addaudithook`, single-use `HoldoutAccessToken` minted only after `S08 PASS` + `precommit.json`, atomic `read_count == 1`, append-only `holdout_ledger.jsonl` (refused by `S02` on repeat splits), and zero `.fit()` calls in `HoldoutAgent` (enforced by AST scan).
- **No CV target-encoding or proxy leakage (I5, I10, I11, I15):** `assert_pipeline_only` requires `Pipeline(ColumnTransformer, ...)`; 3-seed shuffled-label negative control (`0.5011` vs `0.7998` for leaked target encoding); 99-permutation LR test (`p = 0.0100`); univariate leakage screen; AST static scanner (`0` violations across `src/dsagent`).
- **No threshold shopping or post-hoc metric switching (I7, I9, I12, I13):** Frozen `Threshold(source="oof")` with `oof_pred_sha256`; pre-registered `configs/experiment.yaml` SHA-256 checked at every stage; `G_CV_TEST_GAP` reported without re-tuning.

## Repository Map

- `configs/` — Pre-registered [`experiment.yaml`](configs/experiment.yaml), [`profiles/smoke.yaml`](configs/profiles/smoke.yaml), and [`agents.yaml`](configs/agents.yaml)
- `data/raw/` — Committed UCI Adult raw files, [`SOURCE.md`](data/raw/SOURCE.md), and pinned [`checksums.sha256`](data/raw/checksums.sha256)
- `skills/` — 13 project-local `SKILL.md` skills + `references/*.md` + [`skills/README.md`](skills/README.md)
- `src/dsagent/` — Orchestrator, 13 agent/service modules, skills engine, CBR memory, leakage-safe DS primitives, audit guards/scanner, verifier, red-team harness, CLI
- `tests/` — Unit tests, 12 adversarial anti-leakage tests, deliberately leaky AST fixture, and e2e smoke + determinism test (`21/21` passing)
- `artifacts/` — Committed canonical run outputs (`run_manifest.json`, `agent_trace.json`, `trace_digest.txt`, `split_manifest.json`, `precommit.json`, `holdout_certificate.json`, `holdout_ledger.jsonl`, `vault/`, `stages/`, `models/`, `tables/`, `redteam/`)
- `memory/` — Persisted CBR case bank ([`case_bank.jsonl`](memory/case_bank.jsonl): 15 seed + run-learned lessons)
- `reports/` — [`final_report.md`](reports/final_report.md) + 18 PNG figures
- `docs/` — [`architecture.md`](docs/architecture.md), [`anti_reward_hacking.md`](docs/anti_reward_hacking.md), [`skills_overview.md`](docs/skills_overview.md)
- `scripts/` — Data fetcher, architecture renderer, submission verifier

## Reproducibility Hashes (Canonical Run `full-s255`)

- **`configs/experiment.yaml` SHA-256:** `8fc17b552ac2508cc114cb15c1fe867ccdf035859693ce8a43e48506591592d9`
- **Canonical `data_hash`:** `95ed6f33ed1ec83031735a9395a238cd6cd2b441adc8585b5a547bce7e0b68e8`
- **Hold-out file SHA-256:** `b2420bc5724fae69ed12752439b4a53fb5e0574d6cbf400f803d40783864c3a9`
- **Frozen `final_pipeline.joblib` SHA-256:** `508d27767371ca08044c8bc5ce95d4b3321b8d4674baba024ab9b2d7e9d463ae`
- **Canonical `trace_digest.txt`:** `5b56214bff8e0e731cb898d5243e57f428041e4a3cbbb0126f89d09201817ce4` ([`artifacts/trace_digest.txt`](artifacts/trace_digest.txt)) *(exact match requires clean rebuild via `.\run_all.ps1 -RebuildCanonical` so CBR memory starts from seed cases only)*

## Architectural Inspirations & Attribution

- [`K-Dense-AI/agentic-data-scientist`](https://github.com/K-Dense-AI/agentic-data-scientist) — strict Plan/Execute/Review/Reflect separation, `StageOrchestrator`, `CriteriaChecker`, and open `SKILL.md` progressive disclosure.
- [`guosyjlu/DS-Agent`](https://github.com/guosyjlu/DS-Agent) — Case-Based Reasoning (`ExperimentMemory`) retrieving prior lessons and persisting execution feedback.
- [`business-science/ai-data-science-team`](https://github.com/business-science/ai-data-science-team) — `Supervisor`-routed roster of specialized data science agents.
- **Dataset:** UCI Adult Census Income (Barry Becker & Ronny Kohavi, CC BY 4.0) — see [`data/raw/SOURCE.md`](data/raw/SOURCE.md).
- **Code License:** MIT ([`LICENSE`](LICENSE)).
