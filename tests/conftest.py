"""Shared pytest fixtures for unit, adversarial, and e2e smoke tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture()
def synthetic_adult_df() -> pd.DataFrame:
    rng = np.random.default_rng(255)
    n = 400
    df = pd.DataFrame(
        {
            "age": rng.integers(19, 72, size=n),
            "workclass": rng.choice(["Private", "Self-emp-not-inc", "Local-gov", None], size=n, p=[0.7, 0.15, 0.1, 0.05]),
            "fnlwgt": rng.integers(30000, 400000, size=n),
            "education": rng.choice(["HS-grad", "Bachelors", "Masters"], size=n),
            "education-num": rng.choice([9, 13, 14], size=n),
            "marital-status": rng.choice(["Married-civ-spouse", "Never-married", "Divorced"], size=n),
            "occupation": rng.choice(["Exec-managerial", "Prof-specialty", "Craft-repair", None], size=n, p=[0.3, 0.3, 0.35, 0.05]),
            "relationship": rng.choice(["Husband", "Wife", "Not-in-family", "Own-child"], size=n),
            "race": rng.choice(["White", "Black", "Asian-Pac-Islander"], size=n, p=[0.75, 0.15, 0.10]),
            "sex": rng.choice(["Male", "Female"], size=n, p=[0.65, 0.35]),
            "capital-gain": rng.choice([0, 0, 0, 0, 7298, 15024], size=n),
            "capital-loss": rng.choice([0, 0, 0, 0, 0, 1902], size=n),
            "hours-per-week": rng.integers(20, 65, size=n),
            "native-country": rng.choice(["United-States", "Mexico", "India", "Canada"], size=n, p=[0.8, 0.08, 0.06, 0.06]),
        }
    )
    score = (
        0.04 * (df["age"] - 38)
        + 0.45 * (df["education-num"] - 11)
        + 0.03 * (df["hours-per-week"] - 40)
        + 0.8 * (df["capital-gain"] > 0).astype(float)
        + rng.normal(0, 1.0, size=n)
    )
    df["income"] = (score > 0.6).astype(int)
    return df
