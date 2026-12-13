"""Independent post-run cryptographic and protocol verifier (`dsagent verify`)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from dsagent.agents.reporter import REQUIRED_HEADINGS
from dsagent.audit.runtime_guards import authorized_vault_access
from dsagent.audit.static_scan import scan_directory
from dsagent.bus import TraceRecorder
from dsagent.config import hash_config_file
from dsagent.determinism import sha256_file
from dsagent.ds.split import count_ledger_unseals
from dsagent.ds.thresholds import derive_threshold_from_oof, hash_oof_predictions
from dsagent.schemas import Message
from dsagent.skills.registry import SkillRegistry


def verify_artifacts(
    *,
    artifacts_dir: Path,
    reports_dir: Path,
    project_root: Path,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Run the full verification battery over persisted artifacts, trace, certificate, and report."""
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    art = artifacts_dir.resolve()
    rep = reports_dir.resolve()
    root = project_root.resolve()

    # 0. No HALT.json
    halt_exists = (art / "HALT.json").exists()
    add("no_halt_file", not halt_exists, "No HALT.json present" if not halt_exists else "HALT.json found")

    # Load core JSON files
    manifest = json.loads((art / "run_manifest.json").read_text(encoding="utf-8"))
    split_man = json.loads((art / "split_manifest.json").read_text(encoding="utf-8"))
    vault_state = json.loads((art / "vault" / "vault_state.json").read_text(encoding="utf-8"))
    precommit = json.loads((art / "precommit.json").read_text(encoding="utf-8"))
    cert = json.loads((art / "holdout_certificate.json").read_text(encoding="utf-8"))
    trace = json.loads((art / "agent_trace.json").read_text(encoding="utf-8"))
    selection = json.loads((art / "tables" / "selection.json").read_text(encoding="utf-8"))
    neg_ctrl = json.loads((art / "tables" / "neg_control.json").read_text(encoding="utf-8"))

    # 1. Vault single read & ledger count == 1 for this split hash
    split_sha = sha256_file(art / "split_manifest.json")
    ledger_cnt = count_ledger_unseals(art / "holdout_ledger.jsonl", split_sha)
    add(
        "vault_single_read",
        vault_state["read_count"] == 1 and cert["read_count"] == 1,
        f"vault_state.read_count={vault_state['read_count']}, cert.read_count={cert['read_count']}",
    )
    add(
        "ledger_single_unseal_for_split",
        ledger_cnt == 1 and cert["ledger_unseals_for_split"] == 1,
        f"ledger_unseals_for_split={ledger_cnt}",
    )

    # 2. Certificate cryptographic hashes match disk
    precommit_sha = sha256_file(art / "precommit.json")
    pipeline_path = Path(precommit["pipeline_path"])
    if not pipeline_path.is_absolute():
        pipeline_path = (root / pipeline_path).resolve()
    if not pipeline_path.exists():
        pipeline_path = art / "models" / "final_pipeline.joblib"
    pipe_sha = sha256_file(pipeline_path)
    with authorized_vault_access():
        test_file_sha = sha256_file(art / "vault" / "holdout.csv.gz")

    add("cert_split_hash_match", cert["split_manifest_sha256"] == split_sha, f"split_sha={split_sha[:16]}")
    add("cert_precommit_hash_match", cert["precommit_sha256"] == precommit_sha, f"precommit_sha={precommit_sha[:16]}")
    add(
        "cert_pipeline_hash_match",
        cert["pipeline_sha256"] == precommit["pipeline_sha256"] == pipe_sha,
        f"pipeline_sha={pipe_sha[:16]}",
    )
    add(
        "cert_test_file_hash_match",
        cert["test_file_sha256"] == split_man["test_file_sha256"] == test_file_sha,
        f"test_file_sha={test_file_sha[:16]}",
    )

    # 3. Trace ordering: precommit.step < unseal_step, S08 PASS before unseal, no vault access before S09
    msgs = trace["messages"]
    s08_audits = [m for m in msgs if m["stage"] == "S08_pre_unseal_audit" and m["type"] == "AUDIT"]
    s08_pass_steps = [m["step"] for m in s08_audits if m["payload"].get("verdict") == "PASS"]
    unseal_step = int(cert["unseal_step"])
    add(
        "precommit_before_unseal",
        int(precommit["step"]) < unseal_step,
        f"precommit.step={precommit['step']} < unseal_step={unseal_step}",
    )
    add(
        "s08_pass_before_unseal",
        bool(s08_pass_steps) and min(s08_pass_steps) < unseal_step,
        f"s08_pass_steps={s08_pass_steps}, unseal_step={unseal_step}",
    )

    tool_calls = manifest.get("tool_calls", [])
    premature_unseals = [
        tc for tc in tool_calls if tc["tool"] == "vault.unseal" and tc["stage"] != "S09_holdout_unseal"
    ]
    add("no_premature_vault_unseal", len(premature_unseals) == 0, f"premature_unseals={len(premature_unseals)}")

    # 4. Every BLOCK gate on the final attempt of every completed stage passed
    latest_review_by_stage: dict[str, dict[str, Any]] = {}
    for m in msgs:
        if m["type"] == "REVIEW":
            latest_review_by_stage[m["stage"]] = m["payload"]
    block_failures = []
    for st_name, rev_payload in latest_review_by_stage.items():
        for g in rev_payload.get("gates", []):
            if g["severity"] == "BLOCK" and not g["passed"]:
                block_failures.append(f"{st_name}:{g['gate_id']}")
    add("all_block_gates_passed", len(block_failures) == 0, f"block_failures={block_failures}")

    # 4b. Recompute trace_digest from agent_trace.json and match trace_digest.txt
    rec = TraceRecorder(art / "agent_trace.json", art / "trace_digest.txt")
    rec.messages = [Message.model_validate(m) for m in msgs]
    recomputed_digest = rec.compute_digest()
    disk_digest = (art / "trace_digest.txt").read_text(encoding="utf-8").strip()
    add(
        "trace_digest_verified",
        recomputed_digest == disk_digest == trace.get("trace_digest"),
        f"digest={recomputed_digest[:16]}",
    )

    # 5. Negative control & permutation test
    shuf_auc = float(neg_ctrl["shuffled_mean_auc"])
    perm_p = float(neg_ctrl["permutation_pvalue"])
    add(
        "negative_control_in_band",
        0.45 <= shuf_auc <= 0.55 and perm_p < 0.05,
        f"shuffled_mean_auc={shuf_auc:.4f}, perm_p={perm_p:.4f}",
    )

    # 6. Threshold source == oof and oof_pred_sha256 matches selected oof CSV
    thr = cert["threshold"]
    sel_oof_rel = selection["selected_oof_path"]
    sel_oof_path = Path(sel_oof_rel)
    if not sel_oof_path.is_absolute():
        sel_oof_path = root / sel_oof_rel
    if not sel_oof_path.exists():
        sel_oof_path = art / "tables" / f"oof_{cert['selected_model']}_selected.csv"
    oof_df = pd.read_csv(sel_oof_path)
    actual_oof_sha = hash_oof_predictions(oof_df["y_prob"].to_numpy())
    rederived_thr, _ = derive_threshold_from_oof(
        oof_df["y_true"].to_numpy(),
        oof_df["y_prob"].to_numpy(),
        strategy=thr.get("strategy", "f1_max"),
    )
    thr_value_match = abs(float(thr["value"]) - rederived_thr.value) <= 1e-4
    add(
        "threshold_oof_verified",
        thr["source"] == "oof" and thr["oof_pred_sha256"] == actual_oof_sha and thr_value_match,
        f"source={thr['source']}, oof_sha_match={thr['oof_pred_sha256'] == actual_oof_sha}, "
        f"value={thr['value']}==rederived({rederived_thr.value})",
    )

    # 7. Selected model OOF AUC > Dummy + 0.05 and LR present
    metrics_oof = pd.read_csv(art / "tables" / "metrics_oof.csv")
    models_present = set(metrics_oof["model"].tolist())
    dum_auc = float(metrics_oof[metrics_oof["model"] == "dummy_prior"].iloc[0]["roc_auc_mean"])
    sel_auc = float(metrics_oof[metrics_oof["model"] == cert["selected_model"]].iloc[0]["roc_auc_mean"])
    add(
        "beats_dummy_and_has_lr",
        ("logistic_regression" in models_present) and (sel_auc > dum_auc + 0.05),
        f"selected={sel_auc:.4f}, dummy={dum_auc:.4f}, has_lr={'logistic_regression' in models_present}",
    )

    # 8. Config hash pinned & skill hashes match current ./skills/*/SKILL.md
    cfg_sha_trace = manifest["config_sha256"]
    cfg_match = True
    if config_path is not None and config_path.exists():
        cfg_match = hash_config_file(config_path) == cfg_sha_trace
    task_cfg_shas = {
        m["payload"].get("config_sha256")
        for m in msgs
        if m["type"] == "TASK" and "config_sha256" in m["payload"]
    }
    add(
        "config_hash_pinned",
        cfg_match and task_cfg_shas == {cfg_sha_trace},
        f"config_sha={cfg_sha_trace[:16]}, unique_in_trace={len(task_cfg_shas)}",
    )

    reg = SkillRegistry(root)
    current_skills = {r.name: r.sha256 for r in reg.all_refs()}
    trace_skills = {s["name"]: s["sha256"] for s in manifest["skills"]}
    add(
        "skill_hashes_match_disk",
        current_skills == trace_skills,
        f"matched={len(current_skills)}/{len(trace_skills)} skills",
    )

    # 9. Report exists, all 18 headings present, zero unresolved placeholders
    report_path = rep / "final_report.md"
    report_ok = False
    missing_h: list[str] = []
    untraced: list[str] = []
    if report_path.exists():
        rtxt = report_path.read_text(encoding="utf-8")
        missing_h = [h for h in REQUIRED_HEADINGS if h not in rtxt]
        untraced = re.findall(r"\{\{[^}]+\}\}", rtxt)
        report_ok = len(missing_h) == 0 and len(untraced) == 0
    add(
        "report_complete_and_traceable",
        report_ok,
        f"missing_headings={len(missing_h)}, untraced={len(untraced)}",
    )

    # 10. Static AST scan over src/dsagent == 0 violations
    static_v = scan_directory(root / "src" / "dsagent")
    add("static_ast_scan_clean", len(static_v) == 0, f"violations={len(static_v)}")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "passed_count": passed_count,
        "total_count": len(checks),
        "checks": checks,
    }
