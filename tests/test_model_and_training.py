import numpy as np
import pytest
import torch

from ecg_fidelity.metrics import macro_auroc
from ecg_fidelity.model import ResNet1d
from ecg_fidelity.perturbations import printed_view
from ecg_fidelity.ptbxl import LEADS
from ecg_fidelity.training import (
    TrainConfig,
    fit,
    predict,
    random_crops,
    random_printed_views,
)


def toy_dataset(n, seed):
    """Two classes that differ only in amplitude, like voltage criteria for hypertrophy."""
    rng = np.random.default_rng(seed)
    y = np.zeros((n, 2), dtype=np.float32)
    y[np.arange(n), rng.integers(2, size=n)] = 1
    x = rng.normal(size=(n, 12, 300)).astype(np.float32) * (1 + y[:, :1, None])
    return x, y


@pytest.mark.parametrize("length", [250, 1000])
def test_model_accepts_different_signal_lengths(length):
    assert ResNet1d()(torch.randn(2, 12, length)).shape == (2, 5)


def test_random_crops_keep_leads_aligned():
    x = torch.arange(100.0).repeat(4, 12, 1)
    crops = random_crops(x, 30, torch.Generator().manual_seed(0))
    assert crops.shape == (4, 12, 30)
    assert torch.equal(crops, crops[:, :1].expand(-1, 12, -1))
    assert torch.equal(crops.diff(dim=2), torch.ones(4, 12, 29))


def test_training_learns_is_reproducible_and_keeps_the_best_epoch():
    x, y = toy_dataset(256, seed=0)
    x_val, y_val = toy_dataset(128, seed=1)
    config = TrainConfig(epochs=4, batch_size=32, crop=100)
    model, history = fit(x, y, x_val, y_val, config, seed=3, device="cpu")
    again, _ = fit(x, y, x_val, y_val, config, seed=3, device="cpu")

    best = max(row["val_macro_auroc"] for row in history)
    p = predict(model, x_val, crop=100)
    assert best > 0.95
    assert macro_auroc(y_val, p) == pytest.approx(best)
    np.testing.assert_allclose(p, predict(again, x_val, crop=100), atol=1e-5)


def test_predict_covers_the_whole_signal():
    """A change in the final samples must be able to change the prediction."""
    model = ResNet1d()
    x = np.zeros((1, 12, 1000), dtype=np.float32)
    changed = x.copy()
    changed[:, :, -5:] = 5.0
    assert not np.allclose(predict(model, x, crop=300), predict(model, changed, crop=300))


def test_saved_weights_include_input_scaling():
    state = ResNet1d(mean=0.1, std=0.5).state_dict()
    restored = ResNet1d()
    restored.load_state_dict(state)
    assert restored.mean.item() == pytest.approx(0.1)
    assert restored.std.item() == pytest.approx(0.5)


def test_random_printed_views_without_jitter_match_the_printed_view():
    x = np.random.default_rng(0).normal(size=(3, 12, 1000)).astype(np.float32)
    views = random_printed_views(torch.from_numpy(x), 250, 0, torch.Generator().manual_seed(0))
    np.testing.assert_array_equal(views.numpy(), printed_view(x))


def test_random_printed_views_move_whole_columns_and_stay_in_range():
    x = torch.arange(1000.0).repeat(64, 12, 1)
    views = random_printed_views(x, 250, 125, torch.Generator().manual_seed(0))
    starts = views[:, :, 0]
    assert views.shape == (64, 12, 250)
    assert torch.equal(views.diff(dim=2), torch.ones(64, 12, 249))
    assert starts.min() >= 0 and starts.max() <= 750
    columns = [[LEADS.index(lead) for lead in group] for group in (("I", "II", "III"),
               ("AVR", "AVL", "AVF"), ("V1", "V2", "V3"), ("V4", "V5", "V6"))]  # fmt: skip
    for c, rows in enumerate(columns):
        assert (starts[:, rows] == starts[:, rows[:1]]).all()
        assert (starts[:, rows[0]] - 250 * c).abs().max() <= 125
    assert starts[:, 0].unique().numel() > 1


def test_training_accepts_a_custom_input_view():
    x, y = toy_dataset(128, seed=0)
    x_val, y_val = toy_dataset(64, seed=1)
    config = TrainConfig(epochs=2, batch_size=32, crop=250)

    def views(batch, generator):
        return random_printed_views(batch, 75, 10, generator)

    model, history = fit(x, y, x_val[:, :, :75], y_val, config, seed=0, device="cpu", augment=views)
    assert len(history) == 2
    assert predict(model, x_val[:, :, :75], crop=75).shape == (64, 2)
