import numpy as np
import pytest

from ecg_fidelity import perturbations as P
from ecg_fidelity.ptbxl import LEADS


@pytest.fixture
def ecgs():
    t = np.arange(1000) / 100
    rng = np.random.default_rng(0)
    beats = np.sin(2 * np.pi * 1.2 * t) + 0.3 * np.sin(2 * np.pi * 9 * t)
    return (beats * rng.uniform(0.5, 2, size=(8, 12, 1))).astype(np.float32)


@pytest.mark.parametrize(
    ("family", "severity"),
    [(family, severities[-1]) for family, (_, severities, _) in P.FAMILIES.items()],
)
def test_every_family_keeps_shape_and_leaves_input_alone(ecgs, family, severity):
    before = ecgs.copy()
    out = P.apply(ecgs, family, severity)
    assert out.shape == ecgs.shape and out.dtype == ecgs.dtype
    np.testing.assert_array_equal(ecgs, before)
    assert not np.array_equal(out, ecgs)
    np.testing.assert_array_equal(out, P.apply(ecgs, family, severity))


def test_white_noise_hits_the_requested_snr(ecgs):
    for target in (30, 10, 0):
        assert P.snr_db(ecgs, P.apply(ecgs, "white_noise", target)) == pytest.approx(
            target, abs=0.3
        )


def test_snr_of_a_gain_error_matches_the_formula(ecgs):
    assert P.snr_db(ecgs, P.apply(ecgs, "amplitude_scale", 1.5)) == pytest.approx(
        -20 * np.log10(0.5), abs=1e-4
    )
    assert P.snr_db(ecgs, ecgs) == np.inf


def test_baseline_wander_stays_within_its_amplitude(ecgs):
    drift = P.apply(ecgs, "baseline_wander", 0.2) - ecgs
    assert np.abs(drift).max() <= 0.2 + 1e-6
    assert np.abs(drift).max() > 0.1


def test_low_pass_removes_fast_detail_and_keeps_slow(ecgs):
    t = np.arange(1000) / 100
    slow, fast = np.sin(2 * np.pi * 1 * t), np.sin(2 * np.pi * 30 * t)
    x = np.broadcast_to(slow + fast, (1, 12, 1000)).astype(np.float32)
    out = P.low_pass(x, 10, np.random.default_rng(0))[0, 0, 100:-100]
    np.testing.assert_allclose(out, slow[100:-100], atol=0.02)


def test_misalignment_shifts_whole_leads_within_the_limit():
    x = np.tile(np.arange(1000, dtype=np.float32), (4, 12, 1))
    out = P.lead_misalignment(x, 5, np.random.default_rng(0))
    shift = out[:, :, 500] - x[:, :, 500]
    assert np.abs(shift).max() <= 5 and np.unique(shift).size > 1
    np.testing.assert_array_equal(out[:, :, 100:900], x[:, :, 100:900] + shift[..., None])


def test_missing_segments_zero_one_stretch_of_the_right_length():
    x = np.ones((4, 12, 1000), dtype=np.float32)
    out = P.missing_segments(x, 0.25, np.random.default_rng(0))
    assert ((out == 0).sum(axis=2) == 250).all()
    assert (np.diff((out == 0).astype(int), axis=2) == 1).sum(axis=2).max() <= 1


def test_printout_layout_keeps_each_lead_in_its_own_column():
    x = np.ones((1, 12, 1000), dtype=np.float32)
    out = P.printout_layout(x, 4, np.random.default_rng(0))[0]
    visible = {lead: np.flatnonzero(out[i]) for i, lead in enumerate(LEADS)}
    assert visible["II"].size == 1000
    assert (visible["I"].min(), visible["I"].max()) == (0, 249)
    assert (visible["AVL"].min(), visible["AVL"].max()) == (250, 499)
    assert (visible["V6"].min(), visible["V6"].max()) == (750, 999)


def test_printed_view_keeps_the_printed_window_of_each_lead():
    # Each sample holds its time index plus one, so zero means "not shown".
    x = np.arange(1, 1001, dtype=np.float32) * np.ones((2, 12, 1), dtype=np.float32)
    out = P.printed_view(x)
    assert out.shape == (2, 12, 250)
    first = {lead: int(out[0, i, 0]) - 1 for i, lead in enumerate(LEADS)}
    assert [first[lead] for lead in ("I", "II", "AVR", "V2", "V6")] == [0, 0, 250, 500, 750]
    np.testing.assert_array_equal(np.diff(out, axis=2), 1)
    shown = P.printout_layout(x, 4, np.random.default_rng(0))
    for i, lead in enumerate(LEADS):
        if lead != "II":
            np.testing.assert_array_equal(out[:, i], shown[:, i][shown[:, i] != 0].reshape(2, -1))
