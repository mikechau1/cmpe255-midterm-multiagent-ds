"""Stratified train/hold-out splitting, TrainView isolation, and single-read HoldoutVault."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from dsagent.audit.runtime_guards import authorized_vault_access, install_vault_guard
from dsagent.determinism import sha256_file, sha256_json, utc_now_iso
from dsagent.ds.data import DataIntegrityError, canonical_df_sha256, row_content_hashes
from dsagent.schemas import SplitManifest, VaultState


class HoldoutAlreadyConsumedError(RuntimeError):
    """Raised when HoldoutVault.unseal() is invoked more than once."""


@dataclass(frozen=True)
class TrainView:
    """Isolated view exposing strictly training rows and metadata, zero hold-out references."""

    X: pd.DataFrame
    y: pd.Series
    train_data_sha256: str
    split_seed: int
    n_train: int

    def copy_xy(self) -> tuple[pd.DataFrame, pd.Series]:
        return self.X.copy(), self.y.copy()


class HoldoutAccessToken:
    """Single-use capability token minted exclusively by StageOrchestrator after S08 PASS."""

    def __init__(self, *, run_id: str, precommit_sha256: str, issued_step: int) -> None:
        self.run_id = run_id
        self.precommit_sha256 = precommit_sha256
        self.issued_step = issued_step
        self.consumed: bool = False

    def mark_consumed(self) -> None:
        if self.consumed:
            raise HoldoutAlreadyConsumedError("HoldoutAccessToken has already been consumed.")
        self.consumed = True


class HoldoutVault:
    """Cryptographically hashed, single-read hold-out vault with atomic state persistence."""

    def __init__(self, vault_dir: Path, ledger_path: Path) -> None:
        self.vault_dir = vault_dir.resolve()
        self.data_path = self.vault_dir / "holdout.csv.gz"
        self.state_path = self.vault_dir / "vault_state.json"
        self.ledger_path = ledger_path.resolve()

    def _write_state_atomic(self, state: VaultState) -> None:
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.vault_dir / "vault_state.json.tmp"
        with authorized_vault_access():
            tmp.write_text(json.dumps(state.model_dump(mode="json"), indent=2), encoding="utf-8")
            os.replace(tmp, self.state_path)

    def read_state(self) -> VaultState:
        if not self.state_path.exists():
            raise FileNotFoundError(f"Vault state missing: {self.state_path}")
        return VaultState.model_validate_json(self.state_path.read_text(encoding="utf-8"))

    def seal(self, holdout_df: pd.DataFrame, step: int) -> tuple[str, VaultState]:
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        with authorized_vault_access():
            holdout_df.to_csv(
                self.data_path,
                index=False,
                compression={"method": "gzip", "mtime": 0},
                lineterminator="\n",
            )
            file_hash = sha256_file(self.data_path)
        state = VaultState(sealed_at_step=step, read_count=0, reads=[])
        self._write_state_atomic(state)
        install_vault_guard(self.vault_dir)
        return file_hash, state

    def unseal(
        self,
        token: HoldoutAccessToken | None,
        *,
        expected_file_sha256: str,
        step: int,
        split_manifest_sha256: str,
        config_sha256: str,
    ) -> tuple[pd.DataFrame, pd.Series, VaultState, int]:
        if token is None or not isinstance(token, HoldoutAccessToken):
            raise PermissionError("HoldoutVault.unseal() requires a valid HoldoutAccessToken.")
        if token.consumed:
            raise HoldoutAlreadyConsumedError("HoldoutAccessToken already consumed.")

        state = self.read_state()
        if state.read_count >= 1:
            raise HoldoutAlreadyConsumedError(
                f"HoldoutVault already unsealed (read_count={state.read_count})."
            )

        with authorized_vault_access():
            actual_hash = sha256_file(self.data_path)
            if actual_hash != expected_file_sha256:
                raise DataIntegrityError(
                    f"Holdout vault file tampered! Expected {expected_file_sha256}, got {actual_hash}"
                )
            df = pd.read_csv(self.data_path)

        token.mark_consumed()
        read_entry = {
            "step": step,
            "run_id": token.run_id,
            "precommit_sha256": token.precommit_sha256,
            "wall_time": utc_now_iso(),
        }
        new_state = VaultState(
            sealed_at_step=state.sealed_at_step,
            read_count=state.read_count + 1,
            reads=[*state.reads, read_entry],
        )
        self._write_state_atomic(new_state)

        ledger_count = self._append_ledger(
            run_id=token.run_id,
            split_manifest_sha256=split_manifest_sha256,
            config_sha256=config_sha256,
            precommit_sha256=token.precommit_sha256,
            unseal_step=step,
        )

        y_holdout = df["income"].astype(int).reset_index(drop=True)
        X_holdout = df.drop(columns=["income"]).reset_index(drop=True)
        return X_holdout, y_holdout, new_state, ledger_count

    def _append_ledger(
        self,
        *,
        run_id: str,
        split_manifest_sha256: str,
        config_sha256: str,
        precommit_sha256: str,
        unseal_step: int,
    ) -> int:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "run_id": run_id,
            "split_manifest_sha256": split_manifest_sha256,
            "config_sha256": config_sha256,
            "precommit_sha256": precommit_sha256,
            "unseal_step": unseal_step,
            "wall_time": utc_now_iso(),
        }
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return count_ledger_unseals(self.ledger_path, split_manifest_sha256)


def count_ledger_unseals(ledger_path: Path, split_manifest_sha256: str) -> int:
    if not ledger_path.exists():
        return 0
    count = 0
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if obj.get("split_manifest_sha256") == split_manifest_sha256:
            count += 1
    return count


def make_stratified_split_and_seal(
    df: pd.DataFrame,
    *,
    test_size: float,
    seed: int,
    vault: HoldoutVault,
    step: int,
) -> tuple[TrainView, SplitManifest, VaultState, dict[str, Any]]:
    """Split df into stratified train/hold-out, seal hold-out immediately, return TrainView only."""
    idx = np.arange(len(df))
    y_all = df["income"].astype(int).to_numpy()

    train_idx, holdout_idx = train_test_split(
        idx,
        test_size=test_size,
        stratify=y_all,
        random_state=seed,
    )
    train_idx = np.sort(train_idx)
    holdout_idx = np.sort(holdout_idx)

    idx_overlap = len(set(train_idx.tolist()).intersection(set(holdout_idx.tolist())))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    holdout_df = df.iloc[holdout_idx].reset_index(drop=True)

    train_row_hashes = set(row_content_hashes(train_df))
    holdout_row_hashes = set(row_content_hashes(holdout_df))
    row_overlap = len(train_row_hashes.intersection(holdout_row_hashes))
    # Also check feature-only overlap (catches identical features with conflicting labels)
    train_feat_hashes = set(row_content_hashes(train_df.drop(columns=["income"])))
    holdout_feat_hashes = set(row_content_hashes(holdout_df.drop(columns=["income"])))
    feature_overlap = len(train_feat_hashes.intersection(holdout_feat_hashes))

    # Compute deterministic gzip bytes in memory first so we can check ledger BEFORE overwriting vault
    import gzip
    import hashlib
    import io

    buf = io.BytesIO()
    with gzip.GzipFile(filename="holdout.csv", mode="wb", fileobj=buf, mtime=0) as gz:
        gz.write(holdout_df.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    gz_bytes = buf.getvalue()
    pre_test_file_sha256 = hashlib.sha256(gz_bytes).hexdigest()
    train_data_sha256 = canonical_df_sha256(train_df)

    manifest = SplitManifest(
        seed=seed,
        test_size=test_size,
        n_total=len(df),
        n_train=len(train_df),
        n_test=len(holdout_df),
        pos_rate_train=round(float(train_df["income"].mean()), 6),
        pos_rate_test=round(float(holdout_df["income"].mean()), 6),
        train_idx_sha256=sha256_json(train_idx.tolist()),
        test_idx_sha256=sha256_json(holdout_idx.tolist()),
        test_file_sha256=pre_test_file_sha256,
        train_data_sha256=train_data_sha256,
        row_hash_overlap=row_overlap,
    )

    # Invariant I14: refuse to re-seal a split already unsealed in holdout_ledger.jsonl
    manifest_bytes = json.dumps(manifest.model_dump(mode="json"), indent=2).encode("utf-8")
    split_manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    prior_unseals = count_ledger_unseals(vault.ledger_path, split_manifest_sha)
    if prior_unseals > 0:
        raise HoldoutAlreadyConsumedError(
            f"Hold-out split {split_manifest_sha[:16]} was already unsealed {prior_unseals} time(s) "
            f"in {vault.ledger_path}. Refusing to re-seal the same split."
        )

    # Now write exact gz_bytes into vault so file hash matches pre_test_file_sha256 byte-for-byte
    vault.vault_dir.mkdir(parents=True, exist_ok=True)
    with authorized_vault_access():
        vault.data_path.write_bytes(gz_bytes)
        actual_sha = sha256_file(vault.data_path)
    assert actual_sha == pre_test_file_sha256
    vault_state = VaultState(sealed_at_step=step, read_count=0, reads=[])
    vault._write_state_atomic(vault_state)
    install_vault_guard(vault.vault_dir)

    # Discard holdout_df from scope and expose strictly TrainView
    X_train = train_df.drop(columns=["income"]).reset_index(drop=True)
    y_train = train_df["income"].astype(int).reset_index(drop=True)
    del holdout_df, train_df

    train_view = TrainView(
        X=X_train,
        y=y_train,
        train_data_sha256=train_data_sha256,
        split_seed=seed,
        n_train=len(X_train),
    )
    extra = {
        "index_overlap": idx_overlap,
        "row_hash_overlap": row_overlap,
        "feature_only_overlap": feature_overlap,
    }
    return train_view, manifest, vault_state, extra
