---
name: ds-orchestration
description: Govern the fixed multi-agent stage DAG, supervisor routing, and pre-registered configuration pinning.
version: 1.0.0
stage: all
agent: StageOrchestrator
requires_skills: []
allowed_tools: [route, stage.run, state.commit, gates.run]
forbidden:
  - id: skip_predecessor_stage
    rule: "stage_order_violated"
  - id: mutate_preregistered_config
    rule: "config_hash_changed"
inputs:
  - {name: experiment_config, path: configs/experiment.yaml, required: true}
  - {name: agents_config, path: configs/agents.yaml, required: true}
outputs:
  - {name: run_manifest, path: artifacts/run_manifest.json}
  - {name: agent_trace, path: artifacts/agent_trace.json}
  - {name: trace_digest, path: artifacts/trace_digest.txt}
gates:
  - {id: G_STAGE_ORDER, severity: BLOCK}
  - {id: G_CONFIG_HASH_PINNED, severity: BLOCK}
max_retries: 0
references: []
---

## Purpose
Enforce the end-to-end multi-agent orchestration lifecycle (Plan -> Execute -> Review -> Audit -> Reflect) across a fixed stage DAG, guaranteeing strict separation between planning, specialist execution, independent auditing, and single-read hold-out unsealing.

## Procedure
1. Load and hash `configs/experiment.yaml` before executing any stage.
2. Validate all local skills under `./skills/` via `SkillRegistry` with root-confinement checks.
3. For each stage in the fixed DAG (`S01` through `S11`), route a typed `TASK` via `Supervisor`, invoke `Planner` to build a validated `StagePlan`, execute the specialist with tool gating, verify outputs and gates with `CriteriaChecker`, audit cross-cutting invariants with `AntiRewardHackingAuditor`, and record lessons with `StageReflector`.
4. Commit stage state and flush `artifacts/agent_trace.json` and `artifacts/trace_digest.txt` after every stage.

## Rules
- Stages execute strictly in DAG order; no stage may bypass a predecessor.
- `S09_holdout_unseal` is reachable exclusively after `S08_pre_unseal_audit` issues verdict `PASS` and `precommit.json` is written.
- Every inter-agent `Message` must record active `skill_refs` (name, version, SHA-256).

## Anti-Reward-Hacking Constraints
- Never modify `configs/experiment.yaml` fields (metric, selection rule, seed, budgets) after startup.
- Never allow a retry loop back from `S09_holdout_unseal` to modeling or feature engineering.

## Inputs
- `configs/experiment.yaml`: pre-registered experiment specification.
- `configs/agents.yaml`: agent roster, skill bindings, and fixed stage DAG.

## Outputs
- `artifacts/run_manifest.json`: run metadata, skill hashes, config hash, and stage statuses.
- `artifacts/agent_trace.json`: complete structured message trace.
- `artifacts/trace_digest.txt`: wall-time-independent canonical trace SHA-256 digest.

## Verification Gates
- `G_STAGE_ORDER` (BLOCK): confirms all predecessor stages completed before current stage executes.
- `G_CONFIG_HASH_PINNED` (BLOCK): confirms `configs/experiment.yaml` SHA-256 matches startup hash.

## Failure Handling
Any BLOCK failure in `G_STAGE_ORDER` or `G_CONFIG_HASH_PINNED` immediately transitions the orchestrator to `HALT`, writes `HALT.json`, and exits non-zero.
