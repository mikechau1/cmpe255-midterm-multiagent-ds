# Multi-Agent Data Science Architecture

## Design Synthesis

This system synthesizes three open-source multi-agent data science architectures into one reproducible, mechanically audited Python package (`dsagent`):

1. **`K-Dense-AI/agentic-data-scientist`** — strict separation of planning (`Planner`), execution (specialists), objective verification (`CriteriaChecker`), reflection (`StageReflector`), and a fixed macro stage orchestrator (`StageOrchestrator`) with progressive disclosure (`L1` frontmatter -> `L2` body sections -> `L3` reference docs).
2. **`guosyjlu/DS-Agent`** — Case-Based Reasoning (`ExperimentMemory` in `memory/case_bank.jsonl`) combining curated seed cases (`source="seed"`) with run-learned lessons (`source="run"`) retrieved via a 50/50 blend of TF-IDF cosine similarity and dataset meta-feature similarity, with strict hold-out metric stripping (`G_MEMORY_NO_TEST_LEAK`).
3. **`business-science/ai-data-science-team`** — `Supervisor`-routed roster of specialized domain agents (`DataAuditor`, `EDAAgent`, `FeatureEngineer`, `Modeler`, `Evaluator`, `AntiRewardHackingAuditor`, `HoldoutAgent`, `Reporter`), each confined strictly to tools allowed by its bound local `SKILL.md`.

## Fixed 11-Stage DAG

![Architecture Diagram](img/architecture.png)

```text
S01_acquire_audit (DataAuditor)
  -> S02_split_seal (DataAuditor: stratified 80/20 + HoldoutVault sealed)
  -> S03_eda (EDAAgent: TrainView only, 9 figures)
  -> S04_feature_pipeline (FeatureEngineer: ColumnTransformer + univariate screen)
  -> S05_baselines (Modeler: Dummy prior/stratified + LogisticRegression)
  -> S06_tuning (Modeler: seeded Optuna TPE on inner CV folds)
  -> S07_oof_eval (Evaluator: 5-fold OOF metrics, 1-SE selection, calibration, OOF threshold, slices)
  -> S08_pre_unseal_audit (AntiRewardHackingAuditor: AST scan, negative control, fit fingerprint, precommit.json)
  -> S09_holdout_unseal (HoldoutAgent: single-read unseal, frozen scoring, HoldoutCertificate)
  -> S10_report (Reporter: 18-section artifact-traced report)
  -> S11_final_audit (AntiRewardHackingAuditor: independent cryptographic verification)
```

## Per-Stage Execution Loop

Every stage executes a deterministic 7-step loop persisted in `artifacts/agent_trace.json` and `artifacts/stages/<stage>/`:

1. **Pre-stage audit** (`G_STAGE_ORDER`, `G_CONFIG_HASH_PINNED`, `G_NO_VAULT_ACCESS_YET`).
2. **Supervisor** emits a typed `TASK` message to the specialist.
3. **Planner** queries `ExperimentMemory` (`MEMORY_QUERY` / `MEMORY_HIT`), activates the skill's L2 sections (and L3 references when needed), and produces a validated `StagePlan`.
4. **Specialist** executes strictly through `Agent.call_tool()` (enforcing `ToolNotPermitted` against `SKILL.md` `allowed_tools`) -> `StageResult`.
5. **CriteriaChecker** runs every verification gate declared in `SKILL.md` and verifies declared output files -> `ReviewReport`.
6. **AntiRewardHackingAuditor** runs cross-cutting anti-leakage invariants -> `AuditReport`.
7. **StageReflector** persists a `source="run"` lesson into `memory/case_bank.jsonl` and returns `PROCEED`, `RETRY_WITH_REVISION` (bounded by `skill.max_retries`; disabled for `S02`/`S08`/`S09`), or `HALT`.

## Deterministic Policy Mode vs. Optional LLM Adapter

By default (`DSAGENT_LLM=none`), all agents run as deterministic skill-governed policy classes requiring **zero API keys** and producing a bit-identical `trace_digest.txt` across clean runs. An optional `DSAGENT_LLM=anthropic` backend (`src/dsagent/llm/anthropic_backend.py`) can generate natural-language plan/reflection summaries without ever altering tool permissions, hyperparameters, metrics, or verification gate decisions.
