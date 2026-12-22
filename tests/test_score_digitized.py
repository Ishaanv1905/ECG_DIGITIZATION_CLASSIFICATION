import json

import numpy as np
import pandas as pd
import pytest
from test_train_printout_models import fake_ptbxl  # noqa: F401  (pytest fixture)

from ecg_fidelity import ptbxl, score_digitized, train_printout_models
from ecg_fidelity.digitization import remove_baseline
from ecg_fidelity.perturbations import PRINTOUT_COLUMNS, printed_view


def test_remove_baseline_ignores_gaps_and_empty_leads():
    x = np.full((2, 3, 10), np.nan)
    x[0, 0, :4] = [1.0, 2.0, 3.0, 10.0]
    x[0, 1] = 0.5
    out = remove_baseline(x)
    np.testing.assert_allclose(out[0, 0, :4], [-1.5, -0.5, 0.5, 7.5])
    assert np.isnan(out[0, 0, 4:]).all()
    np.testing.assert_allclose(out[0, 1], 0)
    assert np.isnan(out[1]).all()


def test_centred_printed_view_takes_its_median_over_traced_samples_only():
    placed = np.full((1, 12, 1000), np.nan, dtype=np.float16)
    placed[0, 0, :100] = 1.0  # lead I traced for 1 s of its 2.5 s column, 1 mV above zero
    printed = np.nan_to_num(printed_view(placed.astype(np.float32)))
    inputs = score_digitized.trace_inputs(printed, placed)
    np.testing.assert_allclose(inputs["printed_view"][0, 0, :100], 1.0)
    np.testing.assert_allclose(inputs["printed_view_corrected"][0, 0], 0.0)
    assert not any(np.isnan(x).any() for x in inputs.values())
    assert inputs["full_grid"].shape == (1, 12, 1000) and inputs["printed_view"].shape == (
        1,
        12,
        250,
    )


def perfect_traces(signal):
    """What a perfect digitizer would give: each lead in its column, lead II for 10 s."""
    placed = np.full(signal.shape, np.nan, dtype=np.float32)
    for i, lead in enumerate(ptbxl.LEADS):
        start = PRINTOUT_COLUMNS[lead] * 250
        window = slice(0, 1000) if lead == "II" else slice(start, start + 250)
        placed[i, window] = signal[i, window]
    return placed


@pytest.fixture
def scored(fake_ptbxl, tmp_path):  # noqa: F811
    root, database = fake_ptbxl
    matches = database.iloc[:12][["ecg_id", "patient_id", "strat_fold"]].assign(
        id=lambda m: m["ecg_id"] + 1000, matched=True, labelled=True
    )
    matches.to_csv(tmp_path / "matches.csv", index=False)
    models = tmp_path / "models"
    train_printout_models.main(
        [
            "--matches", str(tmp_path / "matches.csv"), "--data-dir", str(root),
            "--out", str(models), "--seeds", "0", "--epochs", "1", "--batch-size", "8",
            "--resamples", "20", "--device", "cpu",
        ]
    )  # fmt: skip

    # Type 0001 is digitized perfectly and type 0004 fails; one more image belongs to a
    # competition ECG with no confident match and must be left out.
    records = ptbxl.load_records(root).loc[matches["ecg_id"]]
    signals = ptbxl.load_signals(root, records)
    placed = np.stack([perfect_traces(s) for s in signals] + [np.full((12, 1000), np.nan)] * 13)
    digitized = tmp_path / "digitized"
    digitized.mkdir()
    np.savez_compressed(
        digitized / "digitized.npz",
        printed=np.nan_to_num(printed_view(placed)).astype(np.float32),
        placed=placed.astype(np.float16),
        snr_db=np.zeros((25, 12), np.float32),
        snr_db_centred=np.zeros((25, 12), np.float32),
    )
    pd.DataFrame(
        {
            "id": [*matches["id"], *matches["id"], 9999],
            "type": ["0001"] * 12 + ["0004"] * 13,
            "ecg_id": -1,
            "failed": [False] * 12 + [True] * 13,
            "rescaled": [False] * 11 + [True] + [False] * 13,
            "snr_db": [30.0] * 12 + [0.0] * 13,
            "snr_db_centred": [31.0] * 12 + [0.0] * 13,
        }
    ).to_csv(digitized / "images.csv", index=False)
    (digitized / "summary.json").write_text(json.dumps({"digitiser": {"name": "stub"}}))

    out = tmp_path / "scores"
    scores = score_digitized.main(
        [
            "--digitized", str(digitized), "--models", str(models),
            "--matches", str(tmp_path / "matches.csv"), "--data-dir", str(root),
            "--simulated-errors", str(tmp_path / "missing.csv"), "--out", str(out),
            "--resamples", "20", "--device", "cpu",
        ]
    )  # fmt: skip
    return scores, out


def test_scoring_run(scored):
    """A perfect digitizer scores what the true signal scores; every type is covered."""
    scores, out = scored
    perfect = scores[scores["type"] == "0001"].set_index("condition")
    assert perfect.loc["layout_aware/as_traced", "auroc_change"] == 0
    assert abs(perfect.loc["standard/as_traced", "auroc_change"]) < 0.05  # traces stored as float16
    assert (perfect["ecgs"] == 12).all() and (perfect["failed"] == 0).all()
    assert perfect.loc["layout_aware/as_traced", "snr_db_median"] == 30
    assert perfect.loc["layout_aware/baseline_corrected", "snr_db_median"] == 31

    assert set(scores["type"]) == {"0001", "0004", "all", "all_rescaled", "all_not_rescaled"}
    assert len(scores) == 5 * len(score_digitized.CONDITIONS)
    pooled = scores.drop_duplicates("type").set_index("type")["images"]
    assert (pooled["all_rescaled"], pooled["all_not_rescaled"]) == (1, 23)
    assert (scores.loc[scores["type"] == "0004", "failed"] == 12).all()
    assert (scores.loc[scores["type"] == "all", "images"] == 24).all()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["images_left_out"] == 1 and summary["trial_run"]
    assert summary["reproduction_max_abs_difference"] < 1e-4
    assert len(np.load(out / "predictions.npz")["layout_aware_as_traced"]) == 24
    assert (out / "auroc_by_image_type.png").exists() and (out / "auroc_change_vs_snr.png").exists()
