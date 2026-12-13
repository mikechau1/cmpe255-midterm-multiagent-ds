"""Command-line interface for dsagent: run | verify | redteam | skills | memory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dsagent.agents.orchestrator import OrchestratorHaltError, StageOrchestrator
from dsagent.memory.case_bank import ExperimentMemory
from dsagent.redteam import run_redteam
from dsagent.skills.gates import GATE_REGISTRY
from dsagent.skills.registry import SkillRegistry
from dsagent.verify import verify_artifacts


def _project_root() -> Path:
    return Path.cwd().resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dsagent", description="Skill-governed multi-agent data science CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run the full multi-agent data science pipeline")
    p_run.add_argument("--config", default="configs/experiment.yaml", help="Path to experiment config YAML")
    p_run.add_argument("--profile", choices=["full", "smoke"], default=None, help="Shortcut profile selector")

    p_ver = sub.add_parser("verify", help="Verify cryptographic & anti-reward-hacking invariants on artifacts")
    p_ver.add_argument("--artifacts", default="artifacts", help="Artifacts directory")
    p_ver.add_argument("--reports", default="reports", help="Reports directory")
    p_ver.add_argument("--config", default="configs/experiment.yaml", help="Experiment config YAML")

    p_rt = sub.add_parser("redteam", help="Run 6 adversarial leakage attacks to prove mechanical detection")
    p_rt.add_argument("--out", default="artifacts/redteam/redteam_report.json", help="Output JSON path")

    p_sk = sub.add_parser("skills", help="Inspect, index, or validate project-local SKILL.md files")
    sk_sub = p_sk.add_subparsers(dest="skills_cmd", required=True)
    sk_sub.add_parser("list", help="List all local skills")
    sk_sub.add_parser("validate", help="Validate all local skills, confinement, tools, gates, and DAG")
    sk_sub.add_parser("index", help="Regenerate skills/README.md index")

    p_mem = sub.add_parser("memory", help="Query or show CBR experiment memory")
    mem_sub = p_mem.add_subparsers(dest="mem_cmd", required=True)
    p_mq = mem_sub.add_parser("query", help="Retrieve top-k sanitized CBR cases for a stage")
    p_mq.add_argument("--stage", required=True, help="Stage id, e.g. S06_tuning")
    p_mq.add_argument("--bank", default="memory/case_bank.jsonl", help="Case bank JSONL path")
    p_mq.add_argument("--top-k", type=int, default=3, help="Number of hits")
    p_ms = mem_sub.add_parser("show", help="Show case bank summary")
    p_ms.add_argument("--bank", default="memory/case_bank.jsonl", help="Case bank JSONL path")

    args = parser.parse_args(argv)
    root = _project_root()

    if args.command == "skills":
        reg = SkillRegistry(root)
        if args.skills_cmd == "list":
            for name in reg.list_names():
                d = reg.get_l1(name)
                print(f"{name:28s} stage={d.spec.stage:22s} agent={d.spec.agent:24s} sha={d.sha256[:12]}")
            return 0
        if args.skills_cmd == "validate":
            names = reg.validate_all(set(GATE_REGISTRY.keys()))
            print(f"OK: validated {len(names)} project-local skills under {reg.skills_dir}")
            return 0
        if args.skills_cmd == "index":
            reg.validate_all(set(GATE_REGISTRY.keys()))
            idx_path = reg.skills_dir / "README.md"
            idx_path.write_text(reg.generate_index_markdown(), encoding="utf-8")
            print(f"Wrote skill index to {idx_path}")
            return 0

    if args.command == "memory":
        mem = ExperimentMemory((root / args.bank).resolve())
        if args.mem_cmd == "show":
            cases = mem.all_cases()
            n_seed = sum(1 for c in cases if c.source == "seed")
            n_run = sum(1 for c in cases if c.source == "run")
            print(f"CBR Case Bank ({args.bank}): {len(cases)} total ({n_seed} seed, {n_run} run)")
            for c in cases:
                print(f"  [{c.source:4s}] {c.case_id:34s} {c.stage:22s} {c.lesson[:72]}")
            return 0
        if args.mem_cmd == "query":
            hits = mem.retrieve(
                stage=args.stage,
                task_signature="binary_classification_tabular_uci_adult_income",
                context=f"Planning stage {args.stage}",
                top_k=args.top_k,
            )
            for c, sc in hits:
                print(f"{sc:.4f} | {c.case_id} ({c.source}) | {c.stage} | {c.lesson}")
            return 0

    if args.command == "run":
        cfg_path = Path("configs/profiles/smoke.yaml") if args.profile == "smoke" else Path(args.config)
        orch = StageOrchestrator(project_root=root, config_path=(root / cfg_path).resolve())
        try:
            state = orch.run()
        except OrchestratorHaltError as exc:
            print(f"ORCHESTRATOR HALTED: {exc}", file=sys.stderr)
            return 2
        cert = state.certificate
        if cert is not None:
            print(
                f"RUN COMPLETE ({state.run_id}): selected={cert.selected_model} ({cert.calibration_method}), "
                f"holdout ROC-AUC={cert.test_metrics['roc_auc']:.4f}, "
                f"PR-AUC={cert.test_metrics['pr_auc']:.4f}, read_count={cert.read_count}"
            )
        return 0

    if args.command == "verify":
        rep = verify_artifacts(
            artifacts_dir=(root / args.artifacts).resolve(),
            reports_dir=(root / args.reports).resolve(),
            project_root=root,
            config_path=(root / args.config).resolve() if args.config else None,
        )
        print(json.dumps(rep, indent=2))
        return 0 if rep["passed"] else 1

    if args.command == "redteam":
        rep = run_redteam(project_root=root, output_path=(root / args.out).resolve())
        print(json.dumps(rep, indent=2))
        return 0 if rep["all_detected"] else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
