---
name: experiment-memory-cbr
description: Retrieve prior seed and run-learned data science lessons via deterministic TF-IDF and dataset meta-feature similarity without leaking hold-out metrics.
version: 1.0.0
stage: all
agent: Planner
requires_skills: [ds-orchestration]
allowed_tools: [memory.retrieve, memory.write]
forbidden:
  - id: leak_holdout_metrics_in_cbr
    rule: "holdout_field_in_retrieved_case"
inputs:
  - {name: case_bank, path: memory/case_bank.jsonl, required: false}
outputs:
  - {name: case_bank_out, path: memory/case_bank.jsonl}
gates:
  - {id: G_MEMORY_NO_TEST_LEAK, severity: BLOCK}
max_retries: 0
references: []
---

## Purpose
Provide Case-Based Reasoning (CBR) memory inspired by `DS-Agent`, enabling `Planner` to ground stage plans in curated seed best practices and lessons accumulated from previous runs while guaranteeing hold-out numbers never leak into future model selection or tuning.

## Procedure
1. Load seed cases (`source="seed"`) and persisted run cases (`source="run"`) from `memory/case_bank.jsonl`.
2. Score candidate cases using a 50/50 blend of TF-IDF cosine similarity (`task_signature + stage + context`) and dataset meta-feature similarity (`n_rows`, `n_features`, `pos_rate`, `frac_categorical`, `max_cardinality`, `missing_frac`) with deterministic `case_id` tie-breaking.
3. Strip all `outcome.holdout_*` fields from retrieved cases before returning them to `Planner`, and log `MEMORY_QUERY` / `MEMORY_HIT` messages to the trace.
4. Persist new stage lessons written by `StageReflector` with `source="run"`.

## Rules
- Retrieved cases may only advise within options already allowed by the stage skill.
- Retrieved cases may never override pre-registered fields in `configs/experiment.yaml`.

## Anti-Reward-Hacking Constraints
- Any case written at `S09` or later stores hold-out metrics strictly under `outcome.holdout_*`, which `retrieve()` strips automatically (`G_MEMORY_NO_TEST_LEAK`).

## Inputs
- `src/dsagent/memory/seed_cases.jsonl` and `memory/case_bank.jsonl`.

## Outputs
- Updated `memory/case_bank.jsonl` and `MEMORY_HIT` entries in `artifacts/agent_trace.json`.

## Verification Gates
- `G_MEMORY_NO_TEST_LEAK` (BLOCK): zero `holdout_*` keys present in any retrieved case passed to `Planner`.

## Failure Handling
If `memory/case_bank.jsonl` does not exist, initialize it deterministically from `seed_cases.jsonl`.
