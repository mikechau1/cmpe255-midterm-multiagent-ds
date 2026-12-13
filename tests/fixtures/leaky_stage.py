"""Deliberately leaky module used exclusively to verify AST static_scan detection."""

import pandas as pd
from sklearn.preprocessing import StandardScaler


def bad_leaky_function(X_train, X_test, y_test, vault):
    scaler = StandardScaler()
    # Violation 1: direct fit_transform outside Pipeline
    _ = scaler.fit_transform(X_train)
    # Violation 2: fitting on X_test / y_test
    scaler.fit(X_test, y_test)
    # Violation 3: direct read_csv of vault holdout
    _ = pd.read_csv("artifacts/vault/holdout.csv.gz")
    # Violation 4: unauthorized vault.unseal()
    return vault.unseal()
