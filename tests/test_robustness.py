import numpy as np
import torch

from ecg_fidelity import perturbations as P
from ecg_fidelity.model import ResNet1d
from ecg_fidelity.robustness import ENSEMBLE, evaluate_conditions, load_models, predict_all

FAMILIES = {name: P.FAMILIES[name] for name in ("white_noise", "printout_layout")}


def tiny_models(seeds=(0, 1)):
    models = {}
    for seed in seeds:
        torch.manual_seed(seed)
        models[f"resnet1d_seed{seed}"] = ResNet1d(widths=(8,)).eval()
    return models


def test_every_condition_is_scored_for_every_model_and_the_ensemble():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 12, 1000)).astype(np.float32)
    y = (rng.random((40, 5)) < 0.4).astype(np.float32)
    models = tiny_models()
    thresholds = {name: np.full(5, 0.5) for name in [*models, ENSEMBLE]}
    results = evaluate_conditions(
        models, x, y, np.arange(40), thresholds, crop=250, resamples=20, families=FAMILIES
    )
    severities = sum(len(severities) for _, severities, _ in FAMILIES.values())
    assert len(results) == (1 + severities) * 3
    assert set(results["model"]) == {*models, ENSEMBLE}
    clean = results[results["family"] == "clean"]
    assert (clean["auroc_change"] == 0).all() and np.isinf(clean["snr_db"]).all()
    noise = results[(results["family"] == "white_noise") & (results["model"] == ENSEMBLE)]
    np.testing.assert_allclose(noise["snr_db"], noise["severity"], atol=0.5)


def test_saved_models_load_and_predict_identically(tmp_path):
    models = {name: ResNet1d() for name in ("resnet1d_seed0", "resnet1d_seed1")}
    for name, model in models.items():
        model.mean.fill_(0.1)
        torch.save(model.state_dict(), tmp_path / f"{name}.pt")
    loaded = load_models(tmp_path, "cpu")
    assert list(loaded) == list(models)
    x = np.random.default_rng(0).normal(size=(3, 12, 1000)).astype(np.float32)
    before, after = predict_all(models, x, 250), predict_all(loaded, x, 250)
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])
