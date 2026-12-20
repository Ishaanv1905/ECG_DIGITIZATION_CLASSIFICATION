import json

import numpy as np
import pandas as pd
import pytest

from ecg_fidelity import competition, match_competition, ptbxl
from ecg_fidelity.perturbations import printout_layout


def smooth_ecgs(n, seed=0, fs=100, seconds=10):
    """Distinct, ECG-like signals: a few random sinusoids per lead, in millivolts."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * seconds)) / fs
    freq = rng.uniform(0.5, 20, size=(n, 12, 4, 1))
    phase = rng.uniform(0, 2 * np.pi, size=(n, 12, 4, 1))
    amplitude = rng.uniform(0.05, 0.5, size=(n, 12, 4, 1))
    return (amplitude * np.sin(2 * np.pi * freq * t + phase)).sum(axis=2)


def upsample(x, fs):
    """Re-sample 100 Hz signals at a higher rate, as the competition files are stored."""
    t = np.arange(int(fs * 10)) / fs
    return np.stack([np.interp(t, np.arange(1000) / 100, lead) for lead in x])


def write_ptbxl_record(root, name, signal):
    digital = np.round(signal * 1000).astype("<i2")
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    digital.T.tofile(root / f"{name}.dat")
    lines = [f"{name} 12 100 1000"]
    for row, lead in zip(digital, ptbxl.LEADS, strict=True):
        lines.append(f"x.dat 16 1000(0)/mV 16 0 {row[0]} {int(row.sum()) % 65536} 0 {lead}")
    (root / f"{name}.hea").write_text("\n".join(lines))


def write_competition_ecg(train_dir, ecg, signal, fs, columns=None):
    folder = train_dir / str(ecg)
    folder.mkdir(parents=True)
    names = columns or ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    pd.DataFrame(signal.T, columns=names).to_csv(folder / f"{ecg}.csv", index=False)
    from PIL import Image

    for kind in ("0001", "0003"):
        Image.new("RGB", (40, 30)).save(folder / f"{ecg}-{kind}.png")


def test_to_100hz_resamples_and_keeps_gaps_missing():
    t = np.arange(5000) / 500
    signal = np.stack([np.sin(2 * np.pi * 5 * t)] * 12)
    signal[3, 1000:2000] = np.nan
    out = competition.to_100hz(signal, 500)
    assert out.shape == (12, 1000)
    np.testing.assert_allclose(
        out[0, 5:-5], np.sin(2 * np.pi * 5 * np.arange(1000) / 100)[5:-5], atol=0.05
    )
    assert np.isnan(out[3, 205:395]).all() and not np.isnan(out[3, :195]).any()
    assert np.isnan(competition.to_100hz(signal[:, :2500], 500)[:, 510:]).all()


def test_signal_columns_are_found_in_any_case_and_order(tmp_path):
    signal = np.arange(12)[:, None] * np.ones((12, 5))
    names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    order = np.random.default_rng(0).permutation(12)
    pd.DataFrame(signal[order].T, columns=[names[i] for i in order]).to_csv(
        tmp_path / "a.csv", index=False
    )
    np.testing.assert_array_equal(competition.read_signal_csv(tmp_path / "a.csv"), signal)
    pd.DataFrame(signal[:11].T, columns=names[:11]).to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(ValueError, match="V6"):
        competition.read_signal_csv(tmp_path / "b.csv")


def test_matching_finds_the_source_of_a_printout_style_signal():
    references = smooth_ecgs(30).astype(np.float32)
    rng = np.random.default_rng(1)
    shown = printout_layout(references[[7, 21]], 4, rng)
    queries = np.where(shown == 0, np.nan, shown)
    queries[1] *= 1000  # the same ECG stored in microvolts
    queries = (
        queries
        + rng.normal(0, 0.01, queries.shape)
        * np.nanmax(np.abs(queries), axis=(1, 2))[:, None, None]
    )
    found = competition.match_to_references(queries, references)
    assert found["reference_index"].tolist() == [7, 21]
    assert (found["correlation"] > 0.98).all() and (found["second_correlation"] < 0.5).all()
    np.testing.assert_allclose(found["gain"], [1, 1000], rtol=0.02)


def test_find_competition_dir(tmp_path):
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "train.csv").write_text("")
    data = tmp_path / "comp"
    (data / "train").mkdir(parents=True)
    (data / "train.csv").write_text("")
    assert competition.find_competition_dir(tmp_path) == data


def test_matching_run_reports_matches_and_training_sizes(tmp_path):
    ptbxl_dir, comp_dir = tmp_path / "ptbxl", tmp_path / "comp"
    pd.DataFrame(
        {"diagnostic": [1, 1], "diagnostic_class": ["MI", "NORM"]}, index=["IMI", "NORM"]
    ).to_csv(ptbxl_dir.mkdir() or ptbxl_dir / "scp_statements.csv")
    # Patient 10 has two ECGs; only one is in the competition, but both must be excluded.
    database = pd.DataFrame(
        {
            "ecg_id": [1, 2, 3, 4, 5, 6],
            "patient_id": [10.0, 10.0, 11.0, 12.0, 13.0, 14.0],
            "scp_codes": ["{'IMI': 100.0}", "{'NORM': 80.0}", "{'NORM': 50.0}",
                          "{'IMI': 90.0}", "{'NORM': 100.0}", "{'SR': 0.0}"],
            "strat_fold": [1, 1, 2, 9, 10, 10],
            "filename_lr": [f"records100/00000/{i:05d}_lr" for i in range(1, 7)],
        }
    )  # fmt: skip
    database.to_csv(ptbxl_dir / "ptbxl_database.csv", index=False)
    signals = smooth_ecgs(6, seed=3)
    for name, signal in zip(database["filename_lr"], signals, strict=True):
        write_ptbxl_record(ptbxl_dir, name, signal)

    (comp_dir / "train").mkdir(parents=True)
    sources = {101: (0, 500), 102: (3, 1000), 103: (4, 250)}  # competition id: (PTB-XL row, fs)
    for ecg, (row, fs) in sources.items():
        write_competition_ecg(comp_dir / "train", ecg, upsample(signals[row], fs), fs)
    pd.DataFrame(
        {"id": list(sources), "fs": [fs for _, fs in sources.values()],
         "sig_len": [fs * 10 for _, fs in sources.values()]}
    ).to_csv(comp_dir / "train.csv", index=False)  # fmt: skip

    out = tmp_path / "out"
    match_competition.main(
        ["--competition-dir", str(comp_dir), "--data-dir", str(ptbxl_dir), "--out", str(out)]
    )
    matches = pd.read_csv(out / "matches.csv", index_col="id")
    assert matches["ecg_id"].to_dict() == {101: 1, 102: 4, 103: 5}
    assert matches["matched"].all() and matches["labelled"].all()

    summary = json.loads((out / "summary.json").read_text())
    assert summary["image_types"]["0003"]["images"] == 3
    assert summary["matching"]["by_fold"] == {"1": 1, "9": 1, "10": 1}
    sizes = summary["training_sizes_without_matched_patients"]
    assert sizes["train"] == {
        "ecgs_before": 3, "ecgs_after": 1, "ecgs_removed": 2, "percent_removed": 66.7,
        "patients_before": 2, "patients_after": 1,
    }  # fmt: skip
    assert sizes["test"]["ecgs_before"] == 1 and sizes["test"]["ecgs_after"] == 0
