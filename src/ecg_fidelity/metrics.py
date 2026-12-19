"""Evaluation for multi-label diagnosis.

Macro AUROC is the headline metric because it needs no threshold and weights rare classes
the same as common ones. F1 uses thresholds chosen on validation data only.
"""

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, f1_score

from .ptbxl import SUPERCLASSES


def auroc_per_class(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """AUROC for each column, or NaN where a class has only positives or only negatives.

    Uses the rank-sum formula on all classes at once. It gives the same values as
    scikit-learn and is much faster, which matters when bootstrapping many conditions.
    """
    positive = y_true == 1
    n_positive = positive.sum(axis=0)
    n_negative = len(y_true) - n_positive
    rank_sum = (rankdata(y_prob, axis=0) * positive).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rank_sum - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative)


def auprc_per_class(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    return np.array(
        [
            average_precision_score(y_true[:, k], y_prob[:, k]) if y_true[:, k].any() else np.nan
            for k in range(y_true.shape[1])
        ]
    )


def macro_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.nanmean(auroc_per_class(y_true, y_prob)))


def best_f1_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """Pick the F1-maximising threshold per class. Call this on validation data only."""
    grid = np.linspace(0.05, 0.95, 91)
    thresholds = np.empty(y_true.shape[1])
    for k in range(y_true.shape[1]):
        scores = [f1_score(y_true[:, k], y_prob[:, k] >= t, zero_division=0) for t in grid]
        thresholds[k] = grid[int(np.argmax(scores))]
    return thresholds


def _patient_resamples(patient_ids: np.ndarray, n_resamples: int, seed: int):
    """Yield row indices for bootstrap samples drawn by patient rather than by ECG.

    ECGs from one patient are correlated, so resampling ECGs would understate uncertainty.
    """
    rng = np.random.default_rng(seed)
    _, patient_index = np.unique(patient_ids, return_inverse=True)
    rows_by_patient = np.split(
        np.argsort(patient_index, kind="stable"), np.cumsum(np.bincount(patient_index))[:-1]
    )
    for _ in range(n_resamples):
        chosen = rng.integers(len(rows_by_patient), size=len(rows_by_patient))
        yield np.concatenate([rows_by_patient[i] for i in chosen])


def bootstrap_macro_auroc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% interval for macro AUROC, resampling patients rather than ECGs."""
    scores = [
        macro_auroc(y_true[rows], y_prob[rows])
        for rows in _patient_resamples(patient_ids, n_resamples, seed)
    ]
    low, high = np.nanpercentile(scores, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_macro_auroc_change(
    y_true: np.ndarray,
    y_prob_reference: np.ndarray,
    y_prob_new: np.ndarray,
    patient_ids: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% interval for the change in macro AUROC from reference to new predictions.

    Both are scored on the same resampled patients each time. That pairing cancels the
    variation due to which patients happen to be in the test set, so a small but consistent
    drop is detected where two separate intervals would simply overlap.
    """
    changes = [
        macro_auroc(y_true[rows], y_prob_new[rows])
        - macro_auroc(y_true[rows], y_prob_reference[rows])
        for rows in _patient_resamples(patient_ids, n_resamples, seed)
    ]
    low, high = np.nanpercentile(changes, [2.5, 97.5])
    return float(low), float(high)


def evaluate(
    y_true: np.ndarray, y_prob: np.ndarray, patient_ids: np.ndarray, thresholds: np.ndarray
) -> dict:
    auroc = auroc_per_class(y_true, y_prob)
    auprc = auprc_per_class(y_true, y_prob)
    f1 = f1_score(y_true, y_prob >= thresholds, average=None, zero_division=0)
    return {
        "macro_auroc": float(np.nanmean(auroc)),
        "macro_auroc_ci95": bootstrap_macro_auroc(y_true, y_prob, patient_ids),
        "macro_auprc": float(np.nanmean(auprc)),
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {
                "positives": int(y_true[:, k].sum()),
                "auroc": float(auroc[k]),
                "auprc": float(auprc[k]),
                "f1": float(f1[k]),
                "threshold": float(thresholds[k]),
            }
            for k, name in enumerate(SUPERCLASSES)
        },
    }
