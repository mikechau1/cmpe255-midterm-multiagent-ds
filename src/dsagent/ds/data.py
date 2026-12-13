"""Deterministic offline dataset loader with SHA-256 verification and allowlisted stateless parsing."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dsagent.determinism import sha256_bytes, sha256_file

ADULT_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]

NUMERIC_COLUMNS = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]

CATEGORICAL_COLUMNS = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

STATELESS_ALLOWLIST = ("strip", "na_map", "label_map", "dedupe_exact")


class DataIntegrityError(ValueError):
    """Raised when raw data files fail SHA-256 verification or schema checks."""


def verify_raw_checksums(raw_dir: Path) -> dict[str, str]:
    ck_path = raw_dir / "checksums.sha256"
    if not ck_path.exists():
        raise DataIntegrityError(f"Missing checksum manifest: {ck_path}")
    verified: dict[str, str] = {}
    for line in ck_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            raise DataIntegrityError(f"Malformed checksum line: {line}")
        expected, fname = parts
        fpath = raw_dir / fname
        if not fpath.exists():
            raise DataIntegrityError(f"Missing raw data file: {fpath}")
        actual = sha256_file(fpath)
        if actual != expected:
            raise DataIntegrityError(
                f"Checksum mismatch for {fname}: expected {expected}, got {actual}"
            )
        verified[fname] = actual
    for req in ("adult.data", "adult.test", "adult.names"):
        if req not in verified:
            raise DataIntegrityError(f"Required raw file not listed in checksums: {req}")
    return verified


def _stateless_strip(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype) == "string":
            out[col] = out[col].astype(str).str.strip()
    return out


def _stateless_na_map(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in CATEGORICAL_COLUMNS:
        out[col] = out[col].replace({"?": np.nan, "": np.nan, "nan": np.nan, "None": np.nan})
    return out


def _stateless_label_map(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    cleaned = out["income"].astype(str).str.strip().str.rstrip(".")
    invalid = set(cleaned.unique()) - {"<=50K", ">50K"}
    if invalid:
        raise DataIntegrityError(f"Unexpected target labels: {sorted(invalid)}")
    out["income"] = (cleaned == ">50K").astype(int)
    return out


def _stateless_dedupe_exact(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    before = len(df)
    out = df.drop_duplicates(keep="first").reset_index(drop=True)
    return out, before - len(out)


def canonical_df_sha256(df: pd.DataFrame) -> str:
    csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return sha256_bytes(csv_bytes)


def row_content_hashes(df: pd.DataFrame) -> list[str]:
    """Stable SHA-256 per row over feature + target values for overlap verification."""
    hashes: list[str] = []
    for row in df.itertuples(index=False, name=None):
        norm = "|".join("" if pd.isna(v) else str(v) for v in row)
        hashes.append(hashlib.sha256(norm.encode("utf-8")).hexdigest())
    return hashes


def load_raw_adult(raw_dir: Path, max_rows: int | None = None, seed: int = 255) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, verify checksums, apply allowlisted stateless normalization, and dedupe."""
    file_checksums = verify_raw_checksums(raw_dir)

    df_train_part = pd.read_csv(
        raw_dir / "adult.data",
        header=None,
        names=ADULT_COLUMNS,
        skipinitialspace=True,
        dtype=str,
    )
    df_test_part = pd.read_csv(
        raw_dir / "adult.test",
        header=None,
        names=ADULT_COLUMNS,
        skiprows=1,
        skipinitialspace=True,
        dtype=str,
    )
    df_raw = pd.concat([df_train_part, df_test_part], ignore_index=True)
    df_raw = df_raw.dropna(how="all").reset_index(drop=True)

    # Apply strictly allowlisted stateless row-wise parsing
    df = _stateless_strip(df_raw)
    df = _stateless_na_map(df)
    df = _stateless_label_map(df)
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)

    n_before_dedupe = len(df)
    df, dropped_dups = _stateless_dedupe_exact(df)
    remaining_dups = int(df.duplicated().sum())

    # Optional deterministic stratified subsample for smoke/CI profiles
    subsampled = False
    if max_rows is not None and max_rows < len(df):
        from sklearn.model_selection import train_test_split

        df, _ = train_test_split(
            df,
            train_size=max_rows,
            stratify=df["income"],
            random_state=seed,
        )
        df = df.reset_index(drop=True)
        subsampled = True

    data_hash = canonical_df_sha256(df)
    missing_pct = {
        col: round(float(df[col].isna().mean() * 100.0), 4)
        for col in df.columns
        if df[col].isna().any()
    }
    audit = {
        "checksums_verified": True,
        "file_checksums": file_checksums,
        "schema_valid": list(df.columns) == ADULT_COLUMNS,
        "n_rows_raw_pooled": n_before_dedupe,
        "dropped_duplicates": int(dropped_dups),
        "remaining_exact_duplicates": remaining_dups,
        "subsampled": subsampled,
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "unique_labels": sorted(int(v) for v in df["income"].unique()),
        "positive_rate": round(float(df["income"].mean()), 6),
        "missing_pct": missing_pct,
        "stateless_ops_applied": list(STATELESS_ALLOWLIST),
        "data_hash": data_hash,
    }
    return df, audit
