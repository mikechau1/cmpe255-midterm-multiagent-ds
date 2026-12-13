"""StageOrchestrator driving the fixed S01..S11 DAG with Plan->Execute->Review->Audit->Reflect."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from dsagent.agents.auditor import AntiRewardHackingAuditor
from dsagent.agents.base import Agent, AgentContext
from dsagent.agents.criteria_checker import CriteriaChecker
from dsagent.agents.data_auditor import DataAuditor
from dsagent.agents.eda_agent import EDAAgent
from dsagent.agents.evaluator import Evaluator
from dsagent.agents.feature_engineer import FeatureEngineer
from dsagent.agents.holdout_agent import HoldoutAgent
from dsagent.agents.modeler import Modeler
from dsagent.agents.planner import Planner
from dsagent.agents.reflector import StageReflector
from dsagent.agents.reporter import Reporter
from dsagent.agents.supervisor import Supervisor
from dsagent.audit.runtime_guards import clear_violation_log
from dsagent.bus import MessageBus, TraceRecorder
from dsagent.config import load_config
from dsagent.determinism import LogicalClock, seed_everything, sha256_file
from dsagent.ds.split import HoldoutAccessToken
from dsagent.llm.backend import get_llm_backend
from dsagent.memory.case_bank import ExperimentMemory
from dsagent.schemas import MsgType, RunState, StageResult
from dsagent.skills.gates import GATE_REGISTRY
from dsagent.skills.registry import SkillRegistry


class OrchestratorHaltError(RuntimeError):
    """Raised when a stage triggers HALT due to a BLOCK gate or AntiRewardHackingAuditor veto."""


class StageOrchestrator:
    """Macro-execution engine synthesizing K-Dense, DS-Agent, and business-science patterns."""

    def __init__(self, project_root: Path, config_path: Path) -> None:
        self.project_root = project_root.resolve()
        self.config_path = config_path.resolve()
        self.config, self.config_sha256 = load_config(self.config_path)

        seed_everything(self.config.seed)
        clear_violation_log()

        self.artifacts_dir = (self.project_root / self.config.artifacts_dir).resolve()
        self.reports_dir = (self.project_root / self.config.reports_dir).resolve()
        self.memory_path = (self.project_root / self.config.memory_path).resolve()

        self.registry = SkillRegistry(self.project_root)
        self.registry.validate_all(set(GATE_REGISTRY.keys()))

        agents_cfg = yaml.safe_load((self.project_root / "configs" / "agents.yaml").read_text(encoding="utf-8"))
        self.stage_dag: list[dict[str, str]] = agents_cfg["stage_dag"]

        self.clock = LogicalClock(0)
        self.recorder = TraceRecorder(
            trace_path=self.artifacts_dir / "agent_trace.json",
            digest_path=self.artifacts_dir / "trace_digest.txt",
        )
        self.bus = MessageBus(self.clock, self.recorder)
        self.memory = ExperimentMemory(self.memory_path)
        self.llm = get_llm_backend()

        run_id = f"{self.config.profile}-s{self.config.seed}"
        self.run_state = RunState(
            run_id=run_id,
            config_sha256=self.config_sha256,
            skills=self.registry.all_refs(),
        )

        self.ctx = AgentContext(
            project_root=self.project_root,
            config=self.config,
            config_path=self.config_path,
            artifacts_dir=self.artifacts_dir,
            reports_dir=self.reports_dir,
            registry=self.registry,
            bus=self.bus,
            memory=self.memory,
            run_state=self.run_state,
            llm=self.llm,
            shared={"stage_dag_order": [s["id"] for s in self.stage_dag]},
        )

        self.supervisor = Supervisor()
        self.planner = Planner()
        self.checker = CriteriaChecker()
        self.auditor = AntiRewardHackingAuditor()
        self.reflector = StageReflector()

        self.specialists: dict[str, Agent] = {
            "DataAuditor": DataAuditor(),
            "EDAAgent": EDAAgent(),
            "FeatureEngineer": FeatureEngineer(),
            "Modeler": Modeler(),
            "Evaluator": Evaluator(),
            "AntiRewardHackingAuditor": self.auditor,
            "HoldoutAgent": HoldoutAgent(),
            "Reporter": Reporter(),
        }

    def run(self, stop_after: str | None = None) -> RunState:
        halt_file = self.artifacts_dir / "HALT.json"
        if halt_file.exists():
            halt_file.unlink()

        for stage_entry in self.stage_dag:
            stage_id = stage_entry["id"]
            agent_name = stage_entry["agent"]
            skill_name = stage_entry["skill"]
            self._run_stage(stage_id=stage_id, agent_name=agent_name, skill_name=skill_name)
            if stop_after == stage_id:
                break

        self._flush_manifest()
        return self.run_state

    def run_single_stage_direct(self, stage_id: str) -> None:
        """Exposed for adversarial testing (e.g. attempting to skip straight to S09)."""
        match = next((s for s in self.stage_dag if s["id"] == stage_id), None)
        if match is None:
            raise KeyError(f"Unknown stage: {stage_id}")
        self._run_stage(stage_id=stage_id, agent_name=match["agent"], skill_name=match["skill"])

    def _run_stage(self, *, stage_id: str, agent_name: str, skill_name: str) -> None:
        skill_doc = self.registry.activate_l2(skill_name)
        specialist = self.specialists[agent_name]
        stage_dir = self.artifacts_dir / "stages" / stage_id
        stage_dir.mkdir(parents=True, exist_ok=True)

        attempt = 0
        revision: dict[str, Any] | None = None

        while True:
            # Enforce stage order & config pinning BEFORE executing specialist
            pre_audit = self.auditor.audit_stage_invariants(self.ctx, stage_id)
            if pre_audit.verdict != "PASS":
                self._halt(stage_id, f"Pre-stage audit failed: {[c.model_dump() for c in pre_audit.checks if not c.passed]}")

            # 1. Supervisor routes TASK
            self.supervisor.route_stage(
                self.ctx,
                stage=stage_id,
                specialist_name=agent_name,
                skill_name=skill_name,
                attempt=attempt,
            )

            # 2. Planner retrieves CBR cases and builds validated StagePlan
            plan, _ = self.planner.build_plan(
                self.ctx,
                stage=stage_id,
                skill_doc=skill_doc,
                attempt=attempt,
                revision=revision,
            )
            (stage_dir / f"plan.a{attempt}.json").write_text(
                json.dumps(plan.model_dump(mode="json"), indent=2), encoding="utf-8"
            )

            # Mint single-use HoldoutAccessToken ONLY immediately prior to S09 if S08 passed + precommit exists
            if stage_id == "S09_holdout_unseal":
                if self.ctx.shared.get("s08_verdict") != "PASS" or self.run_state.precommit is None:
                    self._halt(stage_id, "Cannot mint HoldoutAccessToken: S08 audit did not PASS or precommit missing.")
                pc_path = self.artifacts_dir / "precommit.json"
                self.ctx.shared["holdout_access_token"] = HoldoutAccessToken(
                    run_id=self.run_state.run_id,
                    precommit_sha256=sha256_file(pc_path),
                    issued_step=self.bus.clock.current,
                )

            # 3. Specialist executes plan through gated tools
            try:
                result = specialist.execute(self.ctx, plan)
            except Exception as exc:
                result = StageResult(
                    stage=stage_id,
                    status="error",
                    notes=[f"Exception in {agent_name}: {type(exc).__name__}: {exc}"],
                    data={"exception": str(exc)},
                )

            self.bus.emit(
                sender=agent_name,
                recipient="CriteriaChecker",
                msg_type=MsgType.RESULT,
                stage=stage_id,
                payload={
                    "status": result.status,
                    "metrics": result.metrics,
                    "notes": result.notes,
                    "artifact_count": len(result.artifacts),
                },
                skill_refs=specialist.skill_refs(self.registry),
            )
            (stage_dir / f"result.a{attempt}.json").write_text(
                json.dumps(result.model_dump(mode="json"), indent=2, default=str), encoding="utf-8"
            )

            # 4. CriteriaChecker runs skill gates & output contract
            review = self.checker.review(
                self.ctx, stage=stage_id, skill_doc=skill_doc, result=result
            )
            self.bus.emit(
                sender="CriteriaChecker",
                recipient="AntiRewardHackingAuditor",
                msg_type=MsgType.REVIEW,
                stage=stage_id,
                payload=review.model_dump(mode="json"),
                skill_refs=[skill_doc.to_ref()],
            )
            (stage_dir / f"review.a{attempt}.json").write_text(
                json.dumps(review.model_dump(mode="json"), indent=2), encoding="utf-8"
            )

            # 5. AntiRewardHackingAuditor runs cross-cutting invariants
            audit = self.auditor.audit_stage_invariants(self.ctx, stage_id)
            if stage_id == "S08_pre_unseal_audit":
                s08_ok = review.passed and audit.verdict == "PASS"
                self.ctx.shared["s08_verdict"] = "PASS" if s08_ok else "FAIL"
                if not s08_ok:
                    audit = audit.model_copy(update={"verdict": "FAIL"})
            self.bus.emit(
                sender="AntiRewardHackingAuditor",
                recipient="StageReflector",
                msg_type=MsgType.AUDIT,
                stage=stage_id,
                payload=audit.model_dump(mode="json"),
                skill_refs=self.auditor.skill_refs(self.registry),
            )
            (stage_dir / f"audit.a{attempt}.json").write_text(
                json.dumps(audit.model_dump(mode="json"), indent=2), encoding="utf-8"
            )

            # 6. StageReflector records CBR lesson and chooses PROCEED / RETRY / HALT
            reflection = self.reflector.reflect(
                self.ctx,
                stage=stage_id,
                skill_doc=skill_doc,
                attempt=attempt,
                result=result,
                review=review,
                audit=audit,
            )
            self.bus.emit(
                sender="StageReflector",
                recipient="StageOrchestrator",
                msg_type=MsgType.REFLECTION,
                stage=stage_id,
                payload=reflection.model_dump(mode="json"),
                skill_refs=self.reflector.skill_refs(self.registry),
            )
            (stage_dir / f"reflection.a{attempt}.json").write_text(
                json.dumps(reflection.model_dump(mode="json"), indent=2), encoding="utf-8"
            )

            # 7. Orchestrator commits or retries or halts
            if reflection.next_action == "PROCEED":
                self.run_state.stage_status[stage_id] = "DONE"
                self._flush_manifest()
                return
            if reflection.next_action == "RETRY_WITH_REVISION":
                attempt += 1
                revision = reflection.revision
                continue

            self._halt(stage_id, reflection.diagnosis)

    def _flush_manifest(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = self.artifacts_dir / "run_manifest.json"
        manifest = self.run_state.model_dump(mode="json")
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self.recorder.run_manifest = {
            "run_id": self.run_state.run_id,
            "config_sha256": self.run_state.config_sha256,
            "data_sha256": self.run_state.data_sha256,
            "skills": [s.model_dump(mode="json") for s in self.run_state.skills],
            "stage_status": dict(self.run_state.stage_status),
        }
        self.recorder.flush()

    def _halt(self, stage_id: str, reason: str) -> None:
        self.run_state.stage_status[stage_id] = "HALTED"
        self.bus.emit(
            sender="StageOrchestrator",
            recipient="Supervisor",
            msg_type=MsgType.HALT,
            stage=stage_id,
            payload={"stage": stage_id, "reason": reason},
            skill_refs=[self.registry.get_l1("ds-orchestration").to_ref()],
        )
        self._flush_manifest()
        halt_path = self.artifacts_dir / "HALT.json"
        halt_path.write_text(
            json.dumps({"stage": stage_id, "reason": reason}, indent=2), encoding="utf-8"
        )
        raise OrchestratorHaltError(f"HALT at {stage_id}: {reason}")
