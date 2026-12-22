import json

import numpy as np
import pandas as pd
import pytest
from test_competition import smooth_ecgs, write_ptbxl_record

from ecg_fidelity import ptbxl, train_printout_models

N = 80


@pytest.fixture
def fake_ptbxl(tmp_path):
    """80 labelled ECGs from 60 patients; patients 0-19 have two ECGs each."""
    root = tmp_path / "ptbxl"
    root.mkdir()
    pd.DataFrame(
        {"diagnostic": [1, 1], "diagnostic_class": ["MI", "NORM"]}, index=["IMI", "NORM"]
    ).to_csv(root / "scp_statements.csv")
    rng = np.random.default_rng(0)
    patients = np.concatenate([np.arange(20), np.arange(60)])
    folds = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])[patients % 10]
    database = pd.DataFrame(
        {
            "ecg_id": np.arange(1, N + 1),
            "patient_id": patients.astype(float),
            "scp_codes": np.where(rng.random(N) < 0.5, "{'IMI': 100.0}", "{'NORM': 100.0}"),
            "strat_fold": folds,
            "filename_lr": [f"records100/00000/{i:05d}_lr" for i in range(1, N + 1)],
        }
    )
    database.to_csv(root / "ptbxl_database.csv", index=False)
    for name, signal in zip(database["filename_lr"], smooth_ecgs(N, seed=2), strict=True):
        write_ptbxl_record(root, name, signal)
    return root, database


def test_competition_patients_never_reach_training(fake_ptbxl, tmp_path):
    root, database = fake_ptbxl
    # ECGs 1-4 are confident matches; ECG 5 is a doubtful match, whose patient must still
    # leave training. Patients 0-3 also have a second ECG (rows 20-23), which must go too.
    matches = database.iloc[:5][["ecg_id", "patient_id", "strat_fold"]].assign(
        matched=[True, True, True, True, False], labelled=True
    )
    matches.to_csv(tmp_path / "matches.csv", index=False)

    records = ptbxl.load_records(root)
    sets, sizes = train_printout_models.select_records(records, matches, limit=None)
    assert sets["competition"].index.tolist() == [1, 2, 3, 4]
    removed = {0, 1, 2, 3, 4}
    for split in ptbxl.SPLIT_FOLDS:
        assert not set(sets[split]["patient_id"]) & removed
    assert sum(sizes[s]["ecgs"] for s in ptbxl.SPLIT_FOLDS) == N - 10
    assert sizes["excluded_patients"] == 5


def test_training_run_scores_both_models_on_both_sets(fake_ptbxl, tmp_path):
    root, database = fake_ptbxl
    matches = database.iloc[:12][["ecg_id", "patient_id", "strat_fold"]].assign(
        matched=True, labelled=True
    )
    matches.to_csv(tmp_path / "matches.csv", index=False)
    out = tmp_path / "out"
    summary = train_printout_models.main(
        [
            "--matches", str(tmp_path / "matches.csv"), "--data-dir", str(root),
            "--out", str(out), "--seeds", "0", "1", "--epochs", "1", "--batch-size", "8",
            "--resamples", "20", "--device", "cpu",
        ]
    )  # fmt: skip
    assert summary["sizes"]["competition"]["ecgs"] == 12
    conditions = {"standard/full", "standard/printout_zeroed", "standard/printed_view",
                  "layout_aware/printed_view"}  # fmt: skip
    for name in ("test", "competition"):
        assert set(summary["ensemble"][name]) == conditions
        assert len(summary["auroc_changes"][name]) == 4
        assert all(len(v) == 2 for v in summary["seed_macro_auroc"][name].values())
    assert sorted(p.name for p in out.glob("*.pt")) == [
        "layout_aware_seed0.pt", "layout_aware_seed1.pt", "standard_seed0.pt", "standard_seed1.pt",
    ]  # fmt: skip
    saved = np.load(out / "predictions.npz")
    assert saved["competition_layout_aware_printed_view"].shape == (12, 5)
    assert json.loads((out / "metrics.json").read_text())["config"]["jitter"] == 125
    assert set(pd.read_csv(out / "history.csv")["model"]) == {"standard", "layout_aware"}
