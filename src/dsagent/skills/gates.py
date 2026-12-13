"""Executable verification gates referenced by SKILL.md frontmatter."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from dsagent.config import hash_config_file
from dsagent.determinism import sha256_file
from dsagent.schemas import GateResult, RunState, SkillGateSpec


@dataclass
class GateContext:
    stage: str
    run_state: RunState
    config_path: Path
    project_root: Path
    artifacts_dir: Path
    reports_dir: Path
    stage_data: dict[str, Any] = field(default_factory=dict)
    shared: dict[str, Any] = field(default_factory=dict)


GateFn = Callable[[GateContext, dict[str, Any]], tuple[bool, dict[str, Any], str]]


def _g_stage_order(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    ordered = ctx.shared.get("stage_dag_order", [])
    if ctx.stage not in ordered:
        return False, {"stage": ctx.stage, "known_stages": ordered}, f"Unknown stage '{ctx.stage}' outside DAG"
    idx = ordered.index(ctx.stage)
    missing = [s for s in ordered[:idx] if ctx.run_state.stage_status.get(s) != "DONE"]
    ok = len(missing) == 0
    return ok, {"stage": ctx.stage, "missing_predecessors": missing}, (
        "All predecessors completed" if ok else f"Skipped predecessors: {missing}"
    )


def _g_config_hash_pinned(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    current = hash_config_file(ctx.config_path)
    expected = ctx.run_state.config_sha256
    ok = current == expected
    return ok, {"expected": expected, "actual": current}, (
        "Pre-registered config hash unchanged" if ok else "Config file modified mid-run!"
    )


def _g_checksums(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    ok = bool(ctx.stage_data.get("checksums_verified", False))
    return ok, {"checksums": ctx.stage_data.get("file_checksums", {})}, (
        "Raw file SHA-256 checksums verified" if ok else "Raw file checksum verification failed"
    )


def _g_schema(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    ok = bool(ctx.stage_data.get("schema_valid", False))
    return ok, {"n_rows": ctx.stage_data.get("n_rows"), "n_cols": ctx.stage_data.get("n_cols")}, (
        "Dataset schema validated" if ok else "Dataset schema mismatch"
    )


def _g_label_binary(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    vals = sorted(ctx.stage_data.get("unique_labels", []))
    ok = vals == [0, 1]
    return ok, {"unique_labels": vals}, (
        "Binary target {0, 1} confirmed" if ok else f"Non-binary target: {vals}"
    )


def _g_dedup_done(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    rem = int(ctx.stage_data.get("remaining_exact_duplicates", -1))
    ok = rem == 0
    return ok, {
        "dropped_duplicates": ctx.stage_data.get("dropped_duplicates", 0),
        "remaining_exact_duplicates": rem,
    }, ("Exact duplicates removed" if ok else f"Remaining duplicates: {rem}")


def _g_split_stratified(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    sp = ctx.run_state.split
    if sp is None:
        return False, {}, "No split manifest present"
    max_diff = float(params.get("max_diff", 0.005))
    diff = abs(sp.pos_rate_train - sp.pos_rate_test)
    ok = diff < max_diff
    return ok, {
        "pos_rate_train": sp.pos_rate_train,
        "pos_rate_test": sp.pos_rate_test,
        "abs_diff": diff,
        "max_diff": max_diff,
    }, (f"Stratification diff {diff:.5f} < {max_diff}" if ok else f"Stratification diff {diff:.5f} >= {max_diff}")


def _g_disjoint_idx(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    overlap = int(ctx.stage_data.get("index_overlap", -1))
    ok = overlap == 0
    return ok, {"index_overlap": overlap}, ("Train/test indices disjoint" if ok else f"Index overlap: {overlap}")


def _g_disjoint_rowhash(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    sp = ctx.run_state.split
    if sp is None:
        return False, {}, "No split manifest present"
    ok = sp.row_hash_overlap == 0
    return ok, {"row_hash_overlap": sp.row_hash_overlap}, (
        "Zero train/test row-hash overlap" if ok else f"Row-hash overlap detected: {sp.row_hash_overlap}"
    )


def _g_vault_sealed(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    v = ctx.run_state.vault
    sp = ctx.run_state.split
    vault_file = ctx.artifacts_dir / "vault" / "holdout.csv.gz"
    ok = v is not None and sp is not None and v.read_count == 0 and vault_file.exists()
    return ok, {"sealed": ok, "read_count": v.read_count if v else None}, (
        "HoldoutVault sealed with 0 reads" if ok else "HoldoutVault not properly sealed"
    )


def _g_eda_train_only(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    sp = ctx.run_state.split
    used_hash = ctx.stage_data.get("eda_data_sha256")
    ok = sp is not None and used_hash == sp.train_data_sha256
    return ok, {"expected_train_sha256": sp.train_data_sha256 if sp else None, "used": used_hash}, (
        "EDA executed strictly on TrainView" if ok else "EDA hash does not match TrainView"
    )


def _g_figures_present(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    expected = ctx.stage_data.get("expected_figures", [])
    missing = [f for f in expected if not (ctx.reports_dir / "figures" / f).exists()]
    ok = len(expected) > 0 and len(missing) == 0
    return ok, {"expected_count": len(expected), "missing": missing}, (
        f"All {len(expected)} EDA figures generated" if ok else f"Missing figures: {missing}"
    )


def _g_pipeline_only(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    ok = bool(ctx.stage_data.get("all_pipelines_valid", False))
    return ok, {"checked_pipelines": ctx.stage_data.get("checked_pipelines", [])}, (
        "All preprocessors wrapped in Pipeline/ColumnTransformer" if ok else "Unwrapped transformer detected"
    )


def _g_no_target_in_x(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    cols = ctx.stage_data.get("feature_columns", [])
    forbidden = {"income", "target", "class", "y"}
    overlap = sorted(forbidden.intersection(set(cols)))
    ok = len(overlap) == 0
    return ok, {"forbidden_columns_present": overlap}, (
        "Target column absent from feature matrix" if ok else f"Target column leaked into X: {overlap}"
    )


def _g_single_feature_auc(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    scores: dict[str, float] = ctx.stage_data.get("single_feature_aucs", {})
    warn_thr = float(params.get("warn_max", 0.90))
    block_thr = float(params.get("block_max", 0.98))
    max_feat = max(scores, key=scores.get) if scores else None
    max_auc = scores[max_feat] if max_feat else 0.0
    flagged_block = {k: v for k, v in scores.items() if v > block_thr}
    flagged_warn = {k: v for k, v in scores.items() if warn_thr < v <= block_thr}
    ok = len(flagged_block) == 0
    return ok, {
        "max_feature": max_feat,
        "max_auc": max_auc,
        "flagged_block": flagged_block,
        "flagged_warn": flagged_warn,
    }, (
        f"Max single-feature AUC {max_auc:.4f} ({max_feat}) <= {block_thr}"
        if ok
        else f"Leakage suspect feature(s) > {block_thr}: {flagged_block}"
    )


def _g_baselines_present(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    models = set(ctx.shared.get("baseline_models", []))
    required = {"dummy_prior", "dummy_stratified", "logistic_regression"}
    missing = sorted(required - models)
    ok = len(missing) == 0
    return ok, {"present": sorted(models), "missing": missing}, (
        "Required baselines (Dummy prior/stratified + LR) present" if ok else f"Missing baselines: {missing}"
    )


def _g_tuning_train_only(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    sp = ctx.run_state.split
    hashes = ctx.stage_data.get("study_train_hashes", {})
    ok = sp is not None and bool(hashes) and all(h == sp.train_data_sha256 for h in hashes.values())
    return ok, {"study_train_hashes": hashes}, (
        "All Optuna studies verified on TrainView hash" if ok else "Study train hash mismatch"
    )


def _g_budget_respected(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    counts = ctx.stage_data.get("trial_counts", {})
    max_trials = int(ctx.stage_data.get("max_trials", 0))
    ok = bool(counts) and all(c <= max_trials for c in counts.values())
    return ok, {"trial_counts": counts, "budget": max_trials}, (
        "Optuna trial budgets respected" if ok else f"Trial budget exceeded: {counts} > {max_trials}"
    )


def _g_metrics_complete(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    expected = set(ctx.stage_data.get("expected_metrics", []))
    present = set(ctx.stage_data.get("computed_metrics", []))
    missing = sorted(expected - present)
    ok = bool(expected) and len(missing) == 0
    return ok, {"missing": missing, "computed": sorted(present)}, (
        "All pre-registered metrics computed" if ok else f"Missing metrics: {missing}"
    )


def _g_threshold_oof(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    thr = ctx.shared.get("threshold")
    ok = thr is not None and getattr(thr, "source", None) == "oof" and bool(getattr(thr, "oof_pred_sha256", ""))
    return ok, {
        "source": getattr(thr, "source", None),
        "value": getattr(thr, "value", None),
        "oof_pred_sha256": getattr(thr, "oof_pred_sha256", None),
    }, ("Threshold derived strictly from OOF predictions" if ok else "Threshold not proven OOF-derived")


def _g_selection_rule(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    sel = ctx.shared.get("selection")
    ok = isinstance(sel, dict) and bool(sel.get("selected_model")) and bool(sel.get("rule"))
    return ok, sel or {}, (
        f"Model '{sel.get('selected_model')}' selected via {sel.get('rule')}" if ok else "Model selection missing"
    )


def _g_beats_dummy(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    margin = float(params.get("min_margin", 0.05))
    sel_auc = float(ctx.stage_data.get("selected_oof_auc", 0.0))
    dum_auc = float(ctx.stage_data.get("dummy_oof_auc", 0.5))
    ok = (sel_auc - dum_auc) > margin
    return ok, {"selected_oof_auc": sel_auc, "dummy_oof_auc": dum_auc, "margin": margin}, (
        f"Selected model ({sel_auc:.4f}) beats Dummy ({dum_auc:.4f}) by > {margin}"
        if ok
        else f"Selected model ({sel_auc:.4f}) failed to beat Dummy ({dum_auc:.4f}) by {margin}"
    )


def _g_slices_reported(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    slices = ctx.stage_data.get("slice_groups", [])
    ok = len(slices) >= 3
    return ok, {"slice_groups": slices}, (
        f"Fairness/subgroup slices computed for {slices}" if ok else f"Insufficient slice groups: {slices}"
    )


def _g_min_slice_n(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    suppressed = ctx.stage_data.get("suppressed_slices", [])
    ok = len(suppressed) == 0
    return ok, {"suppressed_slices": suppressed}, (
        "All slices meet min_slice_n" if ok else f"Small slices suppressed (n < threshold): {suppressed}"
    )


def _g_neg_control(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    nc = ctx.shared.get("neg_control", {})
    mean_auc = float(nc.get("shuffled_mean_auc", -1.0))
    perm_p = float(nc.get("permutation_pvalue", 1.0))
    lo = float(params.get("auc_min", 0.45))
    hi = float(params.get("auc_max", 0.55))
    p_max = float(params.get("p_max", 0.05))
    ok = (lo <= mean_auc <= hi) and (perm_p < p_max)
    return ok, {
        "shuffled_mean_auc": mean_auc,
        "band": [lo, hi],
        "permutation_pvalue": perm_p,
        "p_max": p_max,
    }, (
        f"Negative control clean: shuffled AUC={mean_auc:.4f} in [{lo},{hi}], perm p={perm_p:.4f}"
        if ok
        else f"Negative control FAILED: shuffled AUC={mean_auc:.4f}, perm p={perm_p:.4f}"
    )


def _g_imputer_fingerprint(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    fp = ctx.shared.get("fit_fingerprint", {})
    ok = bool(fp.get("passed", False))
    return ok, fp, (
        "Fitted preprocessing statistics match X_train-only recomputation"
        if ok
        else f"Preprocessing fit fingerprint mismatch: {fp.get('mismatches', [])}"
    )


def _g_static_scan_clean(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    violations = ctx.shared.get("static_scan_violations", [])
    ok = len(violations) == 0
    return ok, {"violation_count": len(violations), "violations": violations}, (
        "AST static leakage scan clean (0 violations)"
        if ok
        else f"Static scan found {len(violations)} violation(s)"
    )


def _g_no_vault_access_yet(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    v = ctx.run_state.vault
    ok = v is None or v.read_count == 0
    return ok, {"read_count": v.read_count if v else 0}, (
        "Zero hold-out vault accesses prior to S09" if ok else f"Premature vault access: {v.read_count}"
    )


def _g_audit_passed_before_unseal(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    verdict = ctx.shared.get("s08_verdict")
    ok = verdict == "PASS"
    return ok, {"s08_verdict": verdict}, (
        "S08 pre-unseal audit PASSED" if ok else f"S08 audit did not pass: {verdict}"
    )


def _g_precommit_hash_match(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    pc = ctx.run_state.precommit
    if pc is None:
        return False, {}, "Precommit missing"
    p = Path(pc.pipeline_path)
    if not p.is_absolute():
        p = (ctx.project_root / p).resolve()
    if not p.exists():
        return False, {"pipeline_path": str(p)}, "Precommitted pipeline file missing"
    actual = sha256_file(p)
    ok = actual == pc.pipeline_sha256
    return ok, {"expected": pc.pipeline_sha256, "actual": actual}, (
        "Frozen pipeline SHA-256 matches precommitment" if ok else "Pipeline altered after precommitment!"
    )


def _g_vault_single_read(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    v = ctx.run_state.vault
    ok = v is not None and v.read_count == 1
    return ok, {"read_count": v.read_count if v else 0}, (
        "HoldoutVault unsealed exactly once (read_count == 1)"
        if ok
        else f"Unexpected vault read_count: {v.read_count if v else None}"
    )


def _g_cv_test_gap(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    gap = ctx.stage_data.get("gap")
    if not isinstance(gap, dict) or "abs_gap" not in gap:
        return False, {}, "CV-vs-Test gap evidence missing"
    abs_gap = float(gap["abs_gap"])
    tol = float(gap.get("tolerance", params.get("abs_tol", 0.02)))
    ok = abs_gap <= tol
    return ok, gap, (
        f"CV-vs-Test AUC gap {abs_gap:.5f} <= tolerance {tol:.4f}"
        if ok
        else f"CV-vs-Test AUC gap {abs_gap:.5f} > tolerance {tol:.4f} (reported, never tuned)"
    )


def _g_implausible_score(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    if "test_roc_auc" not in ctx.stage_data:
        return False, {}, "test_roc_auc evidence missing"
    auc_max = float(params.get("auc_max", 0.95))
    test_auc = float(ctx.stage_data["test_roc_auc"])
    ok = test_auc <= auc_max
    return ok, {"test_roc_auc": test_auc, "auc_max": auc_max}, (
        f"Test ROC-AUC {test_auc:.4f} within plausible ceiling <= {auc_max}"
        if ok
        else f"Implausibly high test ROC-AUC {test_auc:.4f} > {auc_max}"
    )


def _g_memory_no_test_leak(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    leaked = ctx.stage_data.get("leaked_holdout_fields", [])
    ok = len(leaked) == 0
    return ok, {"leaked_holdout_fields": leaked}, (
        "CBR retrieval verified clean of hold-out metrics" if ok else f"Holdout metrics leaked into CBR: {leaked}"
    )


def _g_reflection_schema(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    ok = bool(ctx.stage_data.get("reflection_valid", False))
    return ok, {"reflection_valid": ok}, (
        "Reflection conforms to schema" if ok else "Reflection schema validation missing or failed"
    )


def _g_report_numbers_traceable(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    untraced = ctx.stage_data.get("untraced_placeholders", [])
    checked = int(ctx.stage_data.get("traced_metrics_count", 0))
    ok = checked > 0 and len(untraced) == 0
    return ok, {"traced_metrics_count": checked, "untraced": untraced}, (
        f"All {checked} report metrics traced directly to artifacts"
        if ok
        else f"Untraced report metrics: {untraced}"
    )


def _g_report_sections(ctx: GateContext, params: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    missing = ctx.stage_data.get("missing_report_sections", [])
    ok = len(missing) == 0
    return ok, {"missing_sections": missing}, (
        "All required report sections present" if ok else f"Missing report sections: {missing}"
    )


GATE_REGISTRY: dict[str, GateFn] = {
    "G_STAGE_ORDER": _g_stage_order,
    "G_CONFIG_HASH_PINNED": _g_config_hash_pinned,
    "G_CHECKSUMS": _g_checksums,
    "G_SCHEMA": _g_schema,
    "G_LABEL_BINARY": _g_label_binary,
    "G_DEDUP_DONE": _g_dedup_done,
    "G_SPLIT_STRATIFIED": _g_split_stratified,
    "G_DISJOINT_IDX": _g_disjoint_idx,
    "G_DISJOINT_ROWHASH": _g_disjoint_rowhash,
    "G_VAULT_SEALED": _g_vault_sealed,
    "G_EDA_TRAIN_ONLY": _g_eda_train_only,
    "G_FIGURES_PRESENT": _g_figures_present,
    "G_PIPELINE_ONLY": _g_pipeline_only,
    "G_NO_TARGET_IN_X": _g_no_target_in_x,
    "G_SINGLE_FEATURE_AUC": _g_single_feature_auc,
    "G_BASELINES_PRESENT": _g_baselines_present,
    "G_TUNING_TRAIN_ONLY": _g_tuning_train_only,
    "G_BUDGET_RESPECTED": _g_budget_respected,
    "G_METRICS_COMPLETE": _g_metrics_complete,
    "G_THRESHOLD_OOF": _g_threshold_oof,
    "G_SELECTION_RULE": _g_selection_rule,
    "G_BEATS_DUMMY": _g_beats_dummy,
    "G_SLICES_REPORTED": _g_slices_reported,
    "G_MIN_SLICE_N": _g_min_slice_n,
    "G_NEG_CONTROL": _g_neg_control,
    "G_IMPUTER_FINGERPRINT": _g_imputer_fingerprint,
    "G_STATIC_SCAN_CLEAN": _g_static_scan_clean,
    "G_NO_VAULT_ACCESS_YET": _g_no_vault_access_yet,
    "G_AUDIT_PASSED_BEFORE_UNSEAL": _g_audit_passed_before_unseal,
    "G_PRECOMMIT_HASH_MATCH": _g_precommit_hash_match,
    "G_VAULT_SINGLE_READ": _g_vault_single_read,
    "G_CV_TEST_GAP": _g_cv_test_gap,
    "G_IMPLAUSIBLE_SCORE": _g_implausible_score,
    "G_MEMORY_NO_TEST_LEAK": _g_memory_no_test_leak,
    "G_REFLECTION_SCHEMA": _g_reflection_schema,
    "G_REPORT_NUMBERS_TRACEABLE": _g_report_numbers_traceable,
    "G_REPORT_SECTIONS": _g_report_sections,
}


def run_gate(spec: SkillGateSpec, ctx: GateContext) -> GateResult:
    if spec.id not in GATE_REGISTRY:
        return GateResult(
            gate_id=spec.id,
            passed=False,
            severity=spec.severity,
            evidence={},
            message=f"Unknown gate id: {spec.id}",
        )
    fn = GATE_REGISTRY[spec.id]
    passed, evidence, message = fn(ctx, spec.params)
    return GateResult(
        gate_id=spec.id,
        passed=passed,
        severity=spec.severity,
        evidence=evidence,
        message=message,
    )
