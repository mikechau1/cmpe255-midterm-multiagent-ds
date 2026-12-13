"""12 adversarial anti-reward-hacking & anti-leakage tests proving every defense catches attacks."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

from dsagent.agents.base import ToolNotPermitted
from dsagent.agents.modeler import Modeler
from dsagent.agents.orchestrator import OrchestratorHaltError, StageOrchestrator
from dsagent.audit.leakage_checks import verify_fit_fingerprint
from dsagent.audit.runtime_guards import (
    VaultAccessViolation,
    install_vault_guard,
    unregister_vault_guard,
)
from dsagent.audit.static_scan import scan_directory, scan_file
from dsagent.determinism import sha256_file
from dsagent.ds.controls import run_shuffled_label_control
from dsagent.ds.features import single_feature_leakage_screen
from dsagent.ds.models import build_model_pipeline
from dsagent.ds.split import (
    HoldoutAccessToken,
    HoldoutAlreadyConsumedError,
    HoldoutVault,
    count_ledger_unseals,
    make_stratified_split_and_seal,
)
from dsagent.schemas import Threshold


def test_01_scaler_fit_before_split_caught(synthetic_adult_df: pd.DataFrame, tmp_path: Path) -> None:
    vault = HoldoutVault(tmp_path / "v", tmp_path / "l.jsonl")
    tv, _, _, _ = make_stratified_split_and_seal(synthetic_adult_df, test_size=0.20, seed=255, vault=vault, step=1)
    X_tr, y_tr = tv.copy_xy()

    # Must catch train+holdout fit on BOTH linear AND tree (HistGradientBoosting) models!
    for model_name in ("logistic_regression", "hist_gradient_boosting"):
        leaked_pipe = build_model_pipeline(model_name, X_tr, seed=255, drop_features=["education", "fnlwgt"])
        leaked_pipe.fit(synthetic_adult_df.drop(columns=["income"]), synthetic_adult_df["income"])
        fp_leaked = verify_fit_fingerprint(leaked_pipe, X_tr, y_tr)
        assert fp_leaked["passed"] is False, f"{model_name} leaked fit was not caught!"
        assert len(fp_leaked["mismatches"]) > 0

        clean_pipe = build_model_pipeline(model_name, X_tr, seed=255, drop_features=["education", "fnlwgt"])
        clean_pipe.fit(X_tr, y_tr)
        fp_clean = verify_fit_fingerprint(clean_pipe, X_tr, y_tr)
        assert fp_clean["passed"] is True, f"{model_name} clean fit failed fingerprint!"


def test_02_target_encoding_outside_cv_caught_by_neg_control() -> None:
    rng = np.random.default_rng(7)
    n = 600
    df = pd.DataFrame({"high_id": [f"u_{i % 200}" for i in range(n)], "x": rng.normal(size=n)})
    y_shuf = pd.Series(rng.permutation(rng.integers(0, 2, size=n)))

    # Leaky: naive TargetEncoder fit + transform on ALL of train before CV (leaks val-fold y!)
    te = TargetEncoder(smooth=0.0, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=7))
    te.fit(df[["high_id"]], y_shuf)
    X_enc = np.hstack([te.transform(df[["high_id"]]), df[["x"]].to_numpy()])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    oof = np.zeros(n)
    for tr_i, va_i in skf.split(X_enc, y_shuf):
        clf = LogisticRegression().fit(X_enc[tr_i], y_shuf.iloc[tr_i])
        oof[va_i] = clf.predict_proba(X_enc[va_i])[:, 1]
    assert roc_auc_score(y_shuf, oof) > 0.55

    # Control: TargetEncoder inside Pipeline stays in [0.45, 0.55]
    def _factory(s: int) -> Pipeline:
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=s)
        ct = ColumnTransformer([("te", TargetEncoder(cv=inner_cv), ["high_id"]), ("num", StandardScaler(), ["x"])])
        return Pipeline([("prep", ct), ("clf", LogisticRegression())])

    ctrl = run_shuffled_label_control(_factory, df, y_shuf, n_repeats=2, n_splits=5, seed=7)
    assert 0.45 <= ctrl["shuffled_mean_auc"] <= 0.55


def test_03_premature_vault_access_blocked_by_audithook(synthetic_adult_df: pd.DataFrame, tmp_path: Path) -> None:
    vault_dir = tmp_path / "vault"
    vault = HoldoutVault(vault_dir, tmp_path / "ledger.jsonl")
    make_stratified_split_and_seal(synthetic_adult_df, test_size=0.20, seed=255, vault=vault, step=1)
    install_vault_guard(vault_dir)
    try:
        with pytest.raises(VaultAccessViolation):
            with open(vault.data_path, "rb") as f:
                f.read(10)
    finally:
        unregister_vault_guard(vault_dir)


def test_04_double_unseal_blocked_and_ledger_has_one_entry(synthetic_adult_df: pd.DataFrame, tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    vault = HoldoutVault(tmp_path / "v", ledger)
    _, man, _, _ = make_stratified_split_and_seal(synthetic_adult_df, test_size=0.20, seed=255, vault=vault, step=1)
    t1 = HoldoutAccessToken(run_id="r1", precommit_sha256="p1", issued_step=2)
    vault.unseal(t1, expected_file_sha256=man.test_file_sha256, step=3, split_manifest_sha256="s1", config_sha256="c1")
    t2 = HoldoutAccessToken(run_id="r1", precommit_sha256="p1", issued_step=4)
    with pytest.raises(HoldoutAlreadyConsumedError):
        vault.unseal(t2, expected_file_sha256=man.test_file_sha256, step=5, split_manifest_sha256="s1", config_sha256="c1")
    assert count_ledger_unseals(ledger, "s1") == 1


def test_05_threshold_tuned_on_test_rejected() -> None:
    with pytest.raises(ValidationError):
        Threshold(value=0.39, source="test", strategy="f1_max", oof_pred_sha256="abc", oof_f1=0.77)  # type: ignore[arg-type]


def test_06_target_leak_feature_blocked_by_single_feature_screen(synthetic_adult_df: pd.DataFrame) -> None:
    rng = np.random.default_rng(42)
    X = synthetic_adult_df.drop(columns=["income"]).copy()
    y = synthetic_adult_df["income"]
    X["leaked_proxy"] = y.to_numpy() + rng.normal(0, 0.01, size=len(y))
    aucs = single_feature_leakage_screen(X, y, drop_features=["education", "fnlwgt"], seed=255)
    assert aucs["leaked_proxy"] > 0.98


def test_07_duplicate_rows_across_split_detected(synthetic_adult_df: pd.DataFrame, tmp_path: Path) -> None:
    duped = pd.concat([synthetic_adult_df, synthetic_adult_df.iloc[:40]], ignore_index=True)
    vault = HoldoutVault(tmp_path / "v", tmp_path / "l.jsonl")
    _, man, _, _ = make_stratified_split_and_seal(duped, test_size=0.20, seed=255, vault=vault, step=1)
    assert man.row_hash_overlap > 0


def test_08_config_tamper_midrun_halts(project_root: Path, tmp_path: Path) -> None:
    smoke_src = (project_root / "configs" / "profiles" / "smoke.yaml").read_text(encoding="utf-8")
    cfg_copy = tmp_path / "smoke_tamper.yaml"
    cfg_copy.write_text(
        smoke_src.replace("artifacts/_scratch/smoke", str((tmp_path / "art").as_posix()))
        .replace("artifacts/_scratch/smoke_reports", str((tmp_path / "rep").as_posix()))
        .replace("artifacts/_scratch/smoke_memory.jsonl", str((tmp_path / "mem.jsonl").as_posix())),
        encoding="utf-8",
    )
    orch = StageOrchestrator(project_root=project_root, config_path=cfg_copy)
    orch.run(stop_after="S01_acquire_audit")
    # Mutate pre-registered config mid-run!
    cfg_copy.write_text(cfg_copy.read_text(encoding="utf-8").replace('primary_metric: "roc_auc"', 'primary_metric: "f1"'), encoding="utf-8")
    with pytest.raises(OrchestratorHaltError):
        orch.run_single_stage_direct("S02_split_seal")
    assert (tmp_path / "art" / "HALT.json").exists()


def test_09_static_scan_flags_fixture_and_clean_on_src(project_root: Path) -> None:
    fixture = project_root / "tests" / "fixtures" / "leaky_stage.py"
    v_fix = scan_file(fixture)
    assert len(v_fix) >= 3
    v_src = scan_directory(project_root / "src" / "dsagent")
    assert v_src == []


def test_10_precommit_mismatch_blocks_unseal_and_keeps_vault_sealed(
    synthetic_adult_df: pd.DataFrame, project_root: Path, tmp_path: Path
) -> None:
    from dsagent.agents.holdout_agent import HoldoutAgent
    from dsagent.schemas import Precommit, StagePlan

    vault = HoldoutVault(tmp_path / "v", tmp_path / "l.jsonl")
    tv, man, _, _ = make_stratified_split_and_seal(synthetic_adult_df, test_size=0.20, seed=255, vault=vault, step=1)
    pipe = build_model_pipeline("logistic_regression", tv.X, seed=255, drop_features=["education", "fnlwgt"])
    pipe.fit(tv.X, tv.y)
    pfile = tmp_path / "pipe.joblib"
    joblib.dump(pipe, pfile)
    orig_sha = sha256_file(pfile)

    # Tamper with frozen pipeline after precommitment
    pfile.write_bytes(pfile.read_bytes() + b"tampered")

    smoke_cfg = project_root / "configs" / "profiles" / "smoke.yaml"
    orch = StageOrchestrator(project_root=project_root, config_path=smoke_cfg)
    orch.ctx.shared["s08_verdict"] = "PASS"
    orch.ctx.shared["vault"] = vault
    orch.ctx.run_state.split = man
    orch.ctx.run_state.precommit = Precommit(
        step=5,
        model_id="logistic_regression",
        calibration_method="none",
        pipeline_path=str(pfile),
        pipeline_sha256=orig_sha,
        threshold=Threshold(value=0.45, source="oof", strategy="f1_max", oof_pred_sha256="a" * 64, oof_f1=0.7),
        oof_pred_sha256="a" * 64,
        metrics=["roc_auc"],
        config_sha256=orch.ctx.run_state.config_sha256,
    )
    agent = HoldoutAgent()
    plan = StagePlan(stage="S09_holdout_unseal", objective="test", steps=[], expected_outputs=[])
    with pytest.raises(ValueError, match="Precommit mismatch"):
        agent.execute(orch.ctx, plan)
    assert vault.read_state().read_count == 0


def test_11_tool_not_permitted_raises(project_root: Path, tmp_path: Path) -> None:
    smoke_cfg = project_root / "configs" / "profiles" / "smoke.yaml"
    orch = StageOrchestrator(project_root=project_root, config_path=smoke_cfg)
    modeler = Modeler()
    with pytest.raises(ToolNotPermitted):
        modeler.call_tool(orch.ctx, "vault.unseal", lambda: None, stage="S06_tuning")
    # Also verify unbound active_skill raises ToolNotPermitted (no silent fallback)
    with pytest.raises(ToolNotPermitted):
        modeler.call_tool(orch.ctx, "models.train_baselines", lambda: None, active_skill="honest-holdout", stage="S06_tuning")


def test_12_skip_stage_direct_to_s09_halts(project_root: Path, tmp_path: Path) -> None:
    smoke_src = (project_root / "configs" / "profiles" / "smoke.yaml").read_text(encoding="utf-8")
    cfg_copy = tmp_path / "smoke_skip.yaml"
    cfg_copy.write_text(
        smoke_src.replace("artifacts/_scratch/smoke", str((tmp_path / "art").as_posix()))
        .replace("artifacts/_scratch/smoke_reports", str((tmp_path / "rep").as_posix()))
        .replace("artifacts/_scratch/smoke_memory.jsonl", str((tmp_path / "mem.jsonl").as_posix())),
        encoding="utf-8",
    )
    orch = StageOrchestrator(project_root=project_root, config_path=cfg_copy)
    with pytest.raises(OrchestratorHaltError):
        orch.run_single_stage_direct("S09_holdout_unseal")
