"""Pydantic v2 schemas for inter-agent messages, skills, plans, audits, and certificates."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SkillRef(BaseModel):
    name: str
    version: str
    sha256: str


class ArtifactRef(BaseModel):
    path: str
    sha256: str
    kind: Literal["table", "figure", "model", "json", "report"]


class MsgType(StrEnum):
    TASK = "TASK"
    PLAN = "PLAN"
    RESULT = "RESULT"
    REVIEW = "REVIEW"
    AUDIT = "AUDIT"
    REFLECTION = "REFLECTION"
    MEMORY_QUERY = "MEMORY_QUERY"
    MEMORY_HIT = "MEMORY_HIT"
    ROUTE = "ROUTE"
    HALT = "HALT"
    CERT = "CERT"


class Message(BaseModel):
    id: str
    step: int
    wall_time: str
    sender: str
    recipient: str
    type: MsgType
    stage: str
    payload: dict[str, Any] = Field(default_factory=dict)
    skill_refs: list[SkillRef] = Field(default_factory=list)
    parent_id: str | None = None


class PlanStep(BaseModel):
    tool: str
    params: dict[str, Any] = Field(default_factory=dict)
    rationale: str
    skill: str
    needs_reference: str | None = None


class StagePlan(BaseModel):
    stage: str
    objective: str
    steps: list[PlanStep]
    success_gates: list[str] = Field(default_factory=list)
    retrieved_cases: list[str] = Field(default_factory=list)
    attempt: int = 0
    expected_outputs: list[str] = Field(default_factory=list)


class StageResult(BaseModel):
    stage: str
    status: Literal["ok", "error"]
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)


class GateResult(BaseModel):
    gate_id: str
    passed: bool
    severity: Literal["BLOCK", "WARN"]
    evidence: dict[str, Any] = Field(default_factory=dict)
    message: str = ""


class ReviewReport(BaseModel):
    stage: str
    gates: list[GateResult] = Field(default_factory=list)
    outputs_ok: bool
    missing_outputs: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.outputs_ok and all(
            g.passed for g in self.gates if g.severity == "BLOCK"
        )


class AuditReport(BaseModel):
    stage: str
    checks: list[GateResult] = Field(default_factory=list)
    verdict: Literal["PASS", "FAIL"]


class Reflection(BaseModel):
    stage: str
    attempt: int
    diagnosis: str
    lessons: list[str] = Field(default_factory=list)
    next_action: Literal["PROCEED", "RETRY_WITH_REVISION", "HALT"]
    revision: dict[str, Any] | None = None


class Case(BaseModel):
    case_id: str
    source: Literal["seed", "run"]
    task_signature: str
    dataset_meta: dict[str, Any] = Field(default_factory=dict)
    stage: str
    context: str
    action: dict[str, Any] = Field(default_factory=dict)
    outcome: dict[str, Any] = Field(default_factory=dict)
    lesson: str


class SplitManifest(BaseModel):
    seed: int
    test_size: float
    n_total: int
    n_train: int
    n_test: int
    pos_rate_train: float
    pos_rate_test: float
    train_idx_sha256: str
    test_idx_sha256: str
    test_file_sha256: str
    train_data_sha256: str
    row_hash_overlap: int


class VaultState(BaseModel):
    sealed_at_step: int
    read_count: int = 0
    reads: list[dict[str, Any]] = Field(default_factory=list)


class Threshold(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: float
    source: Literal["oof"]
    strategy: str
    oof_pred_sha256: str
    oof_f1: float
    youden_j_threshold: float | None = None


class Precommit(BaseModel):
    step: int
    model_id: str
    calibration_method: str
    pipeline_path: str
    pipeline_sha256: str
    threshold: Threshold
    oof_pred_sha256: str
    metrics: list[str]
    config_sha256: str


class HoldoutCertificate(BaseModel):
    run_id: str
    split_manifest_sha256: str
    precommit_sha256: str
    pipeline_sha256: str
    test_file_sha256: str
    unseal_step: int
    read_count: Literal[1]
    selected_model: str
    calibration_method: str
    threshold: Threshold
    test_metrics: dict[str, float]
    cv_metrics: dict[str, float]
    gap: dict[str, Any]
    neg_control: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)
    ledger_unseals_for_split: int


class SkillForbiddenRule(BaseModel):
    id: str
    pattern: str | None = None
    scope: str | None = None
    rule: str | None = None


class SkillIO(BaseModel):
    name: str
    path: str
    required: bool = True


class SkillGateSpec(BaseModel):
    id: str
    severity: Literal["BLOCK", "WARN"] = "BLOCK"
    params: dict[str, Any] = Field(default_factory=dict)


class SkillSpec(BaseModel):
    name: str
    description: str
    version: str
    stage: str
    agent: str
    requires_skills: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    forbidden: list[SkillForbiddenRule] = Field(default_factory=list)
    inputs: list[SkillIO] = Field(default_factory=list)
    outputs: list[SkillIO] = Field(default_factory=list)
    gates: list[SkillGateSpec] = Field(default_factory=list)
    max_retries: int = 2
    references: list[str] = Field(default_factory=list)


class RunState(BaseModel):
    run_id: str
    config_sha256: str
    data_sha256: str = ""
    skills: list[SkillRef] = Field(default_factory=list)
    stage_status: dict[str, str] = Field(default_factory=dict)
    split: SplitManifest | None = None
    vault: VaultState | None = None
    precommit: Precommit | None = None
    certificate: HoldoutCertificate | None = None
    warnings: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
