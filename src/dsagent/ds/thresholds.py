"""OOF-only threshold derivation (Invariant I7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_curve

from dsagent.determinism import sha256_bytes
from dsagent.schemas import Threshold


def hash_oof_predictions(oof_probs: np.ndarray) -> str:
    arr = np.round(np.asarray(oof_probs, dtype=float), 8)
    payload = "\n".join(f"{v:.8f}" for v in arr).encode("utf-8")
    return sha256_bytes(payload)


def derive_threshold_from_oof(
    y_train: pd.Series | np.ndarray,
    oof_probs: np.ndarray,
    *,
    strategy: str = "f1_max",
    grid_size: int = 181,
) -> tuple[Threshold, pd.DataFrame]:
    """Sole authorized constructor for Threshold(source='oof'). Sweeps strictly on OOF predictions."""
    yt = np.asarray(y_train, dtype=int)
    yp = np.clip(np.asarray(oof_probs, dtype=float), 0.0, 1.0)
    grid = np.linspace(0.05, 0.95, grid_size)

    rows = []
    best_f1 = -1.0
    best_thr = 0.5
    for t in grid:
        pred = (yp >= t).astype(int)
        f1 = float(f1_score(yt, pred, zero_division=0))
        tp = int(((yt == 1) & (pred == 1)).sum())
        fp = int(((yt == 0) & (pred == 1)).sum())
        fn = int(((yt == 1) & (pred == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        rows.append(
            {
                "threshold": round(float(t), 4),
                "f1": round(f1, 6),
                "precision": round(prec, 6),
                "recall": round(rec, 6),
            }
        )
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(t)

    fpr, tpr, roc_thrs = roc_curve(yt, yp)
    youden_idx = int(np.argmax(tpr - fpr))
    youden_thr = float(np.clip(roc_thrs[youden_idx], 0.01, 0.99))

    chosen_thr = best_thr if strategy == "f1_max" else youden_thr
    thr_obj = Threshold(
        value=round(chosen_thr, 4),
        source="oof",
        strategy=strategy,
        oof_pred_sha256=hash_oof_predictions(yp),
        oof_f1=round(best_f1, 6),
        youden_j_threshold=round(youden_thr, 4),
    )
    return thr_obj, pd.DataFrame(rows)
