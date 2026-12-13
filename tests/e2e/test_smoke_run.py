"""End-to-end smoke run test and determinism test (matching trace_digest across two runs)."""

from __future__ import annotations

from pathlib import Path

from dsagent.agents.orchestrator import StageOrchestrator
from dsagent.verify import verify_artifacts


def _make_temp_smoke_config(project_root: Path, run_dir: Path) -> Path:
    raw = (project_root / "configs" / "profiles" / "smoke.yaml").read_text(encoding="utf-8")
    out = run_dir / "smoke.yaml"
    out.write_text(
        raw.replace("artifacts/_scratch/smoke_reports", str((run_dir / "reports").as_posix()))
        .replace("artifacts/_scratch/smoke_memory.jsonl", str((run_dir / "memory.jsonl").as_posix()))
        .replace("artifacts/_scratch/smoke", str((run_dir / "artifacts").as_posix())),
        encoding="utf-8",
    )
    return out


def test_e2e_smoke_run_and_determinism(project_root: Path, tmp_path: Path) -> None:
    import shutil

    dir1 = tmp_path / "run_det"
    dir1.mkdir()
    cfg = _make_temp_smoke_config(project_root, dir1)

    orch1 = StageOrchestrator(project_root=project_root, config_path=cfg)
    state1 = orch1.run()
    assert state1.certificate is not None
    assert state1.certificate.read_count == 1
    assert 0.45 <= state1.certificate.neg_control["shuffled_mean_auc"] <= 0.55
    assert state1.certificate.test_metrics["roc_auc"] > 0.80

    ver1 = verify_artifacts(
        artifacts_dir=dir1 / "artifacts",
        reports_dir=dir1 / "reports",
        project_root=project_root,
        config_path=cfg,
    )
    assert ver1["passed"], f"verify_artifacts failed: {ver1}"
    digest1 = (dir1 / "artifacts" / "trace_digest.txt").read_text(encoding="utf-8").strip()

    # Wipe outputs and re-run identically to prove bit-reproducible trace_digest
    from dsagent.audit.runtime_guards import unregister_vault_guard

    unregister_vault_guard(dir1 / "artifacts" / "vault")
    shutil.rmtree(dir1 / "artifacts")
    shutil.rmtree(dir1 / "reports")
    (dir1 / "memory.jsonl").unlink()

    orch2 = StageOrchestrator(project_root=project_root, config_path=cfg)
    orch2.run()
    digest2 = (dir1 / "artifacts" / "trace_digest.txt").read_text(encoding="utf-8").strip()
    assert digest1 == digest2, "Two clean smoke runs produced different trace_digests!"
