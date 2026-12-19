import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from ecg_fidelity.metrics import (
    auroc_per_class,
    best_f1_thresholds,
    bootstrap_macro_auroc,
    bootstrap_macro_auroc_change,
    evaluate,
    macro_auroc,
)


def noisy_predictions(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, 5)) < 0.3).astype(np.float32)
    return y, np.clip(0.3 + 0.2 * y + rng.normal(0, 0.2, y.shape), 0, 1)


def test_auroc_matches_scikit_learn_including_ties():
    y, p = noisy_predictions()
    p = p.round(1)
    expected = [roc_auc_score(y[:, k], p[:, k]) for k in range(5)]
    np.testing.assert_allclose(auroc_per_class(y, p), expected)


def test_perfect_inverted_and_constant_predictions():
    y, _ = noisy_predictions()
    assert macro_auroc(y, y) == 1.0
    assert macro_auroc(y, 1 - y) == 0.0
    assert macro_auroc(y, np.full_like(y, 0.4)) == 0.5


def test_class_without_positives_is_skipped_not_scored():
    y, p = noisy_predictions()
    without_last = macro_auroc(y[:, :4], p[:, :4])
    y[:, 4] = 0
    assert macro_auroc(y, p) == pytest.approx(without_last)


def test_threshold_separates_classes_when_possible():
    y = np.array([[0], [0], [1], [1]])
    p = np.array([[0.1], [0.2], [0.6], [0.7]])
    threshold = best_f1_thresholds(y, p)[0]
    assert 0.2 < threshold <= 0.6


def test_bootstrap_is_wider_when_ecgs_share_patients():
    y, p = noisy_predictions(100)
    y, p = np.repeat(y, 5, axis=0), np.repeat(p, 5, axis=0)
    low, high = bootstrap_macro_auroc(y, p, np.repeat(np.arange(100), 5), n_resamples=200)
    naive_low, naive_high = bootstrap_macro_auroc(y, p, np.arange(500), n_resamples=200)
    assert low < macro_auroc(y, p) < high
    assert high - low > 1.5 * (naive_high - naive_low)


def test_ecg_with_no_confident_class_is_not_assigned_to_one():
    """The old notebook took argmax of thresholded outputs, turning 'unsure' into class 0."""
    y, _ = noisy_predictions()
    scores = evaluate(y, np.full_like(y, 0.1), np.arange(len(y)), np.full(5, 0.5))
    assert all(c["f1"] == 0 for c in scores["per_class"].values())


def test_paired_change_interval_detects_a_small_consistent_drop():
    y, p = noisy_predictions(n=600)
    patients = np.arange(len(y))
    assert bootstrap_macro_auroc_change(y, p, p, patients, n_resamples=200) == (0.0, 0.0)
    worse = np.clip(p + np.random.default_rng(1).normal(0, 0.1, p.shape), 0, 1)
    low, high = bootstrap_macro_auroc_change(y, p, worse, patients, n_resamples=200)
    assert low < high < 0
    # The unpaired intervals overlap, so only the paired comparison shows the drop is real.
    assert (
        bootstrap_macro_auroc(y, worse, patients, 200)[1]
        > bootstrap_macro_auroc(y, p, patients, 200)[0]
    )
