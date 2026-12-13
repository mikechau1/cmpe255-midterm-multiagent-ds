---
name: stage-reflection
description: Analyze stage execution, gate outcomes, and audit checks to record CBR lessons and decide PROCEED, RETRY_WITH_REVISION, or HALT.
version: 1.0.0
stage: all
agent: StageReflector
requires_skills: [ds-orchestration, experiment-memory-cbr]
allowed_tools: [memory.write]
forbidden:
  - id: retry_holdout_stage
    rule: "stage == 'S09_holdout_unseal' and next_action == 'RETRY_WITH_REVISION'"
inputs:
  - {name: agent_trace, path: artifacts/agent_trace.json, required: false}
outputs:
  - {name: case_bank, path: memory/case_bank.jsonl}
gates:
  - {id: G_REFLECTION_SCHEMA, severity: BLOCK}
max_retries: 0
references: []
---

## Purpose
Implement the K-Dense `StageReflector` + `DS-Agent` feedback loop: inspect `StageResult`, `ReviewReport`, and `AuditReport` after each stage, synthesize concrete lessons into the CBR case bank, and issue a typed `PROCEED`, `RETRY_WITH_REVISION`, or `HALT` transition.

## Procedure
1. Inspect all `BLOCK` and `WARN` gate results in `ReviewReport` and `AuditReport`.
2. If all `BLOCK` checks pass, record a concise lesson case into `ExperimentMemory` and return `PROCEED`.
3. If a `BLOCK` gate fails and `attempt < skill.max_retries` (and stage is retryable), diagnose the failure, select a skill-bounded revision (e.g., compact search space or dropping a suspect feature), and return `RETRY_WITH_REVISION`.
4. Otherwise return `HALT` with explicit root-cause diagnostics.

## Rules
- Revisions must stay strictly inside the stage skill's `allowed_tools` and pre-registered config constraints.
- Stages with `max_retries: 0` (`S02`, `S08`, `S09`) never retry.

## Anti-Reward-Hacking Constraints
- Never bypass a failed `AntiRewardHackingAuditor` check or propose loosening gate thresholds.

## Inputs
- `StageResult`, `ReviewReport`, `AuditReport`, and active `SkillDoc`.

## Outputs
- Per-stage `reflection.a{attempt}.json` and new `source="run"` cases in `memory/case_bank.jsonl`.

## Verification Gates
- `G_REFLECTION_SCHEMA` (BLOCK): reflection output conforms to the Pydantic `Reflection` schema.

## Failure Handling
Any unexpected exception defaults safely to `next_action="HALT"`.
