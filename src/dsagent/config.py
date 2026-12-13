"""Experiment configuration loading and pre-registration SHA-256 pinning."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class ExperimentConfig(BaseModel):
    experiment_name: str
    profile: Literal["full", "smoke"] = "full"
    dataset: str = "uci_adult_income"
    raw_data_dir: str = "data/raw"
    artifacts_dir: str = "artifacts"
    reports_dir: str = "reports"
    memory_path: str = "memory/case_bank.jsonl"

    seed: int = 255
    test_size: float = 0.20
    stratify: bool = True
    max_rows: int | None = None

    primary_metric: str = "roc_auc"
    selection_rule: Literal["one_se_simplest", "best"] = "one_se_simplest"
    complexity_order: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)

    cv_outer_folds: int = 5
    cv_inner_folds: int = 3
    cv_inner_seed: int = 1
    n_jobs: int = 1

    models_to_tune: list[str] = Field(default_factory=list)
    optuna_trials: int = 20
    optuna_timeout_sec: int | None = None
    calibration_methods: list[str] = Field(default_factory=lambda: ["none", "sigmoid", "isotonic"])
    calibration_cv_folds: int = 5
    threshold_strategy: str = "f1_max"

    neg_control_repeats: int = 3
    permutation_n_permutations: int = 30
    single_feature_auc_warn: float = 0.90
    single_feature_auc_block: float = 0.98
    cv_test_gap_abs_tol: float = 0.02
    cv_test_gap_k_std: float = 3.0
    implausible_auc_max: float = 0.95
    min_slice_n: int = 50
    drop_features: list[str] = Field(default_factory=lambda: ["education", "fnlwgt"])
    sensitive_columns: list[str] = Field(default_factory=lambda: ["sex", "race"])
    slice_columns: list[str] = Field(
        default_factory=lambda: ["sex", "race", "age_band", "marital-status"]
    )


def hash_config_file(path: Path) -> str:
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest()


def load_config(path: Path) -> tuple[ExperimentConfig, str]:
    raw_bytes = path.read_bytes()
    data = yaml.safe_load(raw_bytes.decode("utf-8"))
    cfg = ExperimentConfig.model_validate(data)
    return cfg, hashlib.sha256(raw_bytes).hexdigest()
