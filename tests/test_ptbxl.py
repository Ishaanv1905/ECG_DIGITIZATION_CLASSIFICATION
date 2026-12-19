import numpy as np
import pandas as pd
import pytest

from ecg_fidelity import ptbxl

CODE_TO_CLASS = {"IMI": "MI", "AMI": "MI", "LAFB": "CD", "NORM": "NORM", "LVH": "HYP"}


def write_record(folder, digital, gain=1000.0, baseline=0, leads=ptbxl.LEADS):
    """Write a WFDB format-16 recording the way PTB-XL stores them."""
    digital = digital.astype("<i2")
    digital.T.tofile(folder / "rec.dat")
    lines = [f"rec {len(leads)} 100 {digital.shape[1]}"]
    for row, lead in zip(digital, leads, strict=True):
        checksum = int(row.sum()) % 65536
        lines.append(f"rec.dat 16 {gain}({baseline})/mV 16 0 {row[0]} {checksum} 0 {lead}")
    (folder / "rec.hea").write_text("\n".join(lines))
    return folder / "rec"


@pytest.fixture
def digital():
    return np.random.default_rng(0).integers(-3000, 3000, size=(12, 1000))


def test_labels_keep_every_diagnosis():
    vector = ptbxl.superclass_vector({"IMI": 100.0, "LAFB": 50.0, "SR": 0.0}, CODE_TO_CLASS)
    assert dict(zip(ptbxl.SUPERCLASSES, vector, strict=True)) == {
        "NORM": 0, "MI": 1, "STTC": 0, "CD": 1, "HYP": 0,
    }  # fmt: skip


def test_labels_do_not_depend_on_code_order():
    forward = ptbxl.superclass_vector({"IMI": 1.0, "LVH": 1.0}, CODE_TO_CLASS)
    backward = ptbxl.superclass_vector({"LVH": 1.0, "IMI": 1.0}, CODE_TO_CLASS)
    np.testing.assert_array_equal(forward, backward)


def test_load_records_uses_recommended_folds_and_drops_unlabelled(tmp_path):
    pd.DataFrame(
        {"diagnostic": [1, 1, np.nan], "diagnostic_class": ["MI", "NORM", np.nan]},
        index=["IMI", "NORM", "SR"],
    ).to_csv(tmp_path / "scp_statements.csv")
    pd.DataFrame(
        {
            "ecg_id": [1, 2, 3, 4],
            "patient_id": [10.0, 11.0, 12.0, 13.0],
            "scp_codes": ["{'IMI': 100.0}", "{'NORM': 80.0}", "{'SR': 0.0}", "{'NORM': 1.0}"],
            "strat_fold": [8, 9, 10, 10],
            "filename_lr": ["a", "b", "c", "d"],
        }
    ).to_csv(tmp_path / "ptbxl_database.csv", index=False)

    records = ptbxl.load_records(tmp_path)
    assert records["split"].to_dict() == {1: "train", 2: "val", 4: "test"}


def test_patient_in_two_splits_is_rejected():
    records = pd.DataFrame({"patient_id": [1, 1, 2], "split": ["train", "test", "val"]})
    with pytest.raises(ValueError, match="more than one split"):
        ptbxl.check_no_patient_overlap(records)


def test_read_signal_converts_to_millivolts(tmp_path, digital):
    path = write_record(tmp_path, digital, gain=200.0, baseline=10)
    np.testing.assert_allclose(ptbxl.read_signal(path), (digital - 10) / 200.0, rtol=1e-5)


def test_read_signal_rejects_corrupt_data(tmp_path, digital):
    path = write_record(tmp_path, digital)
    content = bytearray((tmp_path / "rec.dat").read_bytes())
    content[100] ^= 0xFF
    (tmp_path / "rec.dat").write_bytes(content)
    with pytest.raises(ValueError, match="checksum"):
        ptbxl.read_signal(path)


def test_read_signal_rejects_unexpected_lead_order(tmp_path, digital):
    path = write_record(tmp_path, digital, leads=ptbxl.LEADS[::-1])
    with pytest.raises(ValueError, match="unexpected signal line"):
        ptbxl.read_signal(path)
