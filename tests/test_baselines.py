import numpy as np

from ecg_fidelity.baselines import (
    fit_logistic_regression,
    handcrafted_features,
    prevalence_baseline,
)
from ecg_fidelity.metrics import macro_auroc


def test_baselines_have_expected_shapes():
    features = handcrafted_features(np.random.default_rng(0).normal(size=(3, 12, 1000)))
    assert features.shape == (3, 12 * 14)
    assert np.isfinite(features).all()
    np.testing.assert_allclose(prevalence_baseline(np.array([[1, 0], [0, 0]]), 2), [[0.5, 0]] * 2)


def test_logistic_regression_learns_a_simple_rule():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 4))
    y = (x[:, :2] > 0).astype(np.float32)
    model = fit_logistic_regression(x[:200], y[:200], x[200:], y[200:])
    assert macro_auroc(y[200:], model.predict_proba(x[200:])) > 0.95
