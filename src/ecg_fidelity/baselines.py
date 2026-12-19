"""Simple baselines that the neural network has to beat to justify itself."""

import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import macro_auroc
from .ptbxl import SAMPLING_RATE

PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
FREQUENCY_BANDS = ((0.5, 4), (4, 8), (8, 15), (15, 30), (30, 45))


def prevalence_baseline(y_train: np.ndarray, n: int) -> np.ndarray:
    """Predict each class's training frequency for every ECG. AUROC is 0.5 by construction."""
    return np.tile(y_train.mean(axis=0), (n, 1))


def handcrafted_features(signals: np.ndarray) -> np.ndarray:
    """Amplitude percentiles, spread and log band power for each lead."""
    percentiles = np.percentile(signals, PERCENTILES, axis=2)
    frequencies, power = welch(signals, fs=SAMPLING_RATE, nperseg=256, axis=2)
    bands = [
        np.log(power[..., (frequencies >= low) & (frequencies < high)].sum(axis=2) + 1e-8)
        for low, high in FREQUENCY_BANDS
    ]
    roughness = np.abs(np.diff(signals, axis=2)).mean(axis=2)
    features = np.stack([*percentiles, signals.std(axis=2), roughness, *bands], axis=2)
    return features.reshape(len(signals), -1)


def fit_logistic_regression(
    x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray
) -> OneVsRestClassifier:
    """One logistic regression per class, with regularisation chosen on validation AUROC."""
    best_model, best_score = None, -np.inf
    for strength in (0.001, 0.01, 0.1, 1.0):
        model = OneVsRestClassifier(
            make_pipeline(StandardScaler(), LogisticRegression(C=strength, max_iter=2000))
        ).fit(x_train, y_train)
        score = macro_auroc(y_val, model.predict_proba(x_val))
        if score > best_score:
            best_model, best_score = model, score
    return best_model
