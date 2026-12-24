"""Competition metric: mean of binary F1 (BFRB vs not) and macro F1 with non-BFRB collapsed."""

import numpy as np
from sklearn.metrics import f1_score

from .config import N_BFRB


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Score integer class labels (classes ``0..N_BFRB-1`` are the BFRB targets)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    binary = f1_score(y_true < N_BFRB, y_pred < N_BFRB, zero_division=0)
    macro = f1_score(
        np.minimum(y_true, N_BFRB),
        np.minimum(y_pred, N_BFRB),
        labels=range(N_BFRB + 1),
        average="macro",
        zero_division=0,
    )
    return {"score": float((binary + macro) / 2), "binary_f1": float(binary), "macro_f1": float(macro)}


def score_modes(y: np.ndarray, pred_full: np.ndarray, pred_imu: np.ndarray) -> dict[str, dict[str, float]]:
    """Score both sensor modes and the 50/50 mixture that the hidden test set is made of."""
    return {
        "full": score(y, pred_full),
        "imu": score(y, pred_imu),
        "mixed": score(np.concatenate([y, y]), np.concatenate([pred_full, pred_imu])),
    }
