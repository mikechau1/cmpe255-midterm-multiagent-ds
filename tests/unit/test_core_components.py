"""Unit tests for Pydantic schemas, split, vault, features, metrics, and CBR memory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from dsagent.ds.data import DataIntegrityError
from dsagent.ds.evaluation import compute_binary_metrics, compute_ece
from dsagent.ds.features import make_preprocessor
from dsagent.ds.split import (
    HoldoutAccessToken,
    HoldoutAlreadyConsumedError,
    HoldoutVault,
    make_stratified_split_and_seal,
)
from dsagent.ds.thresholds import derive_threshold_from_oof
from dsagent.memory.case_bank import ExperimentMemory
from dsagent.schemas import Case, HoldoutCertificate, Threshold


def test_schemas_certificate_read_count_strict() -> None:
    thr = Threshold(value=0.45, source="oof", strategy="f1_max", oof_pred_sha256="abc", oof_f1=0.71)
    cert = HoldoutCertificate(
        run_id="r1",
        split_manifest_sha256="a",
        precommit_sha256="b",
        pipeline_sha256="c",
        test_file_sha256="d",
        unseal_step=10,
        read_count=1,
        selected_model="lightgbm",
        calibration_method="none",
        threshold=thr,
        test_metrics={"roc_auc": 0.92},
        cv_metrics={"roc_auc": 0.92},
        gap={"abs_gap": 0.0},
        neg_control={"shuffled_mean_auc": 0.5},
        ledger_unseals_for_split=1,
    )
    roundtrip = HoldoutCertificate.model_validate_json(cert.model_dump_json())
    assert roundtrip.read_count == 1

    with pytest.raises(ValidationError):
        HoldoutCertificate.model_validate({**cert.model_dump(), "read_count": 2})


def test_split_stratified_disjoint_and_trainview(synthetic_adult_df: pd.DataFrame, tmp_path: Path) -> None:
    v1 = HoldoutVault(tmp_path / "v1", tmp_path / "l1.jsonl")
    v2 = HoldoutVault(tmp_path / "v2", tmp_path / "l2.jsonl")

    tv1, man1, st1, ex1 = make_stratified_split_and_seal(
        synthetic_adult_df, test_size=0.20, seed=255, vault=v1, step=2
    )
    tv2, man2, _, _ = make_stratified_split_and_seal(
        synthetic_adult_df, test_size=0.20, seed=255, vault=v2, step=2
    )

    assert abs(man1.pos_rate_train - man1.pos_rate_test) < 0.015
    assert ex1["index_overlap"] == 0
    assert man1.row_hash_overlap == 0
    assert st1.read_count == 0
    assert man1.train_idx_sha256 == man2.train_idx_sha256
    assert man1.test_idx_sha256 == man2.test_idx_sha256
    assert not hasattr(tv1, "X_test")
    assert not hasattr(tv1, "holdout")


def test_vault_token_single_read_and_tamper_detection(synthetic_adult_df: pd.DataFrame, tmp_path: Path) -> None:
    vault = HoldoutVault(tmp_path / "vault", tmp_path / "ledger.jsonl")
    _, man, _, _ = make_stratified_split_and_seal(
        synthetic_adult_df, test_size=0.20, seed=255, vault=vault, step=1
    )

    # Without token -> PermissionError
    with pytest.raises(PermissionError):
        vault.unseal(
            None,
            expected_file_sha256=man.test_file_sha256,
            step=5,
            split_manifest_sha256="sp",
            config_sha256="cfg",
        )

    # Valid single unseal succeeds
    tok = HoldoutAccessToken(run_id="r1", precommit_sha256="pc", issued_step=4)
    X_ho, y_ho, state, cnt = vault.unseal(
        tok,
        expected_file_sha256=man.test_file_sha256,
        step=5,
        split_manifest_sha256="sp",
        config_sha256="cfg",
    )
    assert len(X_ho) == man.n_test
    assert len(y_ho) == man.n_test
    assert state.read_count == 1
    assert cnt == 1

    # Second unseal even with fresh token -> HoldoutAlreadyConsumedError
    tok2 = HoldoutAccessToken(run_id="r1", precommit_sha256="pc", issued_step=6)
    with pytest.raises(HoldoutAlreadyConsumedError):
        vault.unseal(
            tok2,
            expected_file_sha256=man.test_file_sha256,
            step=7,
            split_manifest_sha256="sp",
            config_sha256="cfg",
        )

    # Tampered vault file -> DataIntegrityError
    v_tamper = HoldoutVault(tmp_path / "vault_tamper", tmp_path / "ledger2.jsonl")
    _, man_t, _, _ = make_stratified_split_and_seal(
        synthetic_adult_df, test_size=0.20, seed=255, vault=v_tamper, step=1
    )
    from dsagent.audit.runtime_guards import authorized_vault_access

    with authorized_vault_access():
        v_tamper.data_path.write_bytes(b"corrupted-bytes")
    tok3 = HoldoutAccessToken(run_id="r2", precommit_sha256="pc", issued_step=2)
    with pytest.raises(DataIntegrityError):
        v_tamper.unseal(
            tok3,
            expected_file_sha256=man_t.test_file_sha256,
            step=3,
            split_manifest_sha256="sp2",
            config_sha256="cfg",
        )


def test_features_unseen_categories_and_columntransformer(synthetic_adult_df: pd.DataFrame) -> None:
    X = synthetic_adult_df.drop(columns=["income"])
    y = synthetic_adult_df["income"]
    for kind in ("linear", "tree"):
        ct = make_preprocessor(kind, X, drop_features=["education", "fnlwgt"])  # type: ignore[arg-type]
        assert isinstance(ct, ColumnTransformer)
        ct.fit(X.iloc[:300], y.iloc[:300])
        X_unseen = X.iloc[300:].copy()
        X_unseen.loc[X_unseen.index[0], "native-country"] = "Brand-New-Country"
        out = ct.transform(X_unseen)
        assert out.shape[0] == len(X_unseen)
        assert not np.isnan(out).any()


def test_metrics_ece_and_oof_threshold() -> None:
    y = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 1])
    p = np.array([0.05, 0.15, 0.35, 0.65, 0.85, 0.92, 0.42, 0.78, 0.20, 0.88])
    m = compute_binary_metrics(y, p, threshold=0.5)
    assert np.isclose(m["roc_auc"], roc_auc_score(y, p), atol=1e-5)
    assert np.isclose(m["pr_auc"], average_precision_score(y, p), atol=1e-5)
    assert np.isclose(m["brier_score"], brier_score_loss(y, p), atol=1e-5)
    assert 0.0 <= compute_ece(y, p, n_bins=5) <= 1.0

    thr, curve = derive_threshold_from_oof(y, p)
    assert thr.source == "oof"
    assert len(thr.oof_pred_sha256) == 64
    assert np.isclose(thr.oof_f1, curve["f1"].max(), atol=1e-5)


def test_cbr_deterministic_and_strips_holdout_fields(tmp_path: Path) -> None:
    bank = tmp_path / "bank.jsonl"
    mem = ExperimentMemory(bank)
    mem.add_case(
        Case(
            case_id="run-test-S09",
            source="run",
            task_signature="binary_classification_tabular_uci_adult_income",
            dataset_meta={"n_rows": 45000, "n_features": 12, "pos_rate": 0.24},
            stage="S09_holdout_unseal",
            context="Holdout scoring stage",
            action={"stage": "S09"},
            outcome={"status": "PROCEED", "holdout_test_roc_auc": 0.928, "holdout_f1": 0.71},
            lesson="Honest hold-out scored ONCE: ROC-AUC=0.9280, PR-AUC=0.8300.",
        )
    )
    h1 = mem.retrieve(
        stage="S09_holdout_unseal",
        task_signature="binary_classification_tabular_uci_adult_income",
        context="Holdout scoring stage",
        top_k=5,
    )
    h2 = mem.retrieve(
        stage="S09_holdout_unseal",
        task_signature="binary_classification_tabular_uci_adult_income",
        context="Holdout scoring stage",
        top_k=5,
    )
    assert [c.case_id for c, _ in h1] == [c.case_id for c, _ in h2]
    assert len(mem.last_raw_leaks) > 0, "Expected raw lesson hold-out leak to be flagged!"
    for case, _ in h1:
        assert not any(k.startswith("holdout_") for k in case.outcome)
        assert "0.9280" not in case.lesson
