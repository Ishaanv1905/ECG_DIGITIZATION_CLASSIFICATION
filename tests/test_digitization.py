import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_competition import smooth_ecgs, upsample, write_competition_ecg

from ecg_fidelity import competition, digitize_competition
from ecg_fidelity.digitization import (
    digitized_printed_view,
    downsample,
    lead_snr,
    place_traces,
)
from ecg_fidelity.perturbations import printed_view, printout_layout
from ecg_fidelity.ptbxl import LEADS


def printed_window(i, fs=500):
    """Sample range of lead i's printout column: leads 0-2 in the first, 3-5 in the second..."""
    width = int(2.5 * fs)
    return slice(i // 3 * width, (i // 3 + 1) * width)


def traces_from(signal_100hz, fs=500):
    """What a perfect digitizer returns: 2.5 s per lead from its column, 10 s for lead II."""
    high = upsample(signal_100hz, fs)
    return {
        lead: high[i] if lead == "II" else high[i, printed_window(i, fs)]
        for i, lead in enumerate(LEADS)
    }


def test_downsample_keeps_the_trace_length_in_seconds():
    t = np.arange(1250) / 500
    out = downsample(np.sin(2 * np.pi * 2 * t), 500)
    assert out.shape == (250,) and not np.isnan(out).any()
    expected = np.sin(2 * np.pi * 2 * np.arange(250) / 100)
    np.testing.assert_allclose(out[1:-1], expected[1:-1], atol=0.01)  # edges average fewer samples


def printout_truth(signal, fs=500):
    """A true signal as the competition stores it: each lead only in its printed column."""
    high = upsample(signal, fs)
    out = np.full_like(high, np.nan)
    for i, lead in enumerate(LEADS):
        window = slice(None) if lead == "II" else printed_window(i, fs)
        out[i, window] = high[i, window]
    return out


def as_truth(signal, fs=500):
    """The 100 Hz true signal after the round trip the competition's signals take."""
    return competition.to_100hz(printout_truth(signal, fs), fs)


def test_traces_are_placed_at_their_printed_columns():
    signal = smooth_ecgs(1, seed=4)[0]
    traces = traces_from(signal)
    traces["V5"] = None
    placed = place_traces(traces, 500)
    shown = printout_layout(signal[None], 4, None)[0]
    for i, lead in enumerate(LEADS):
        if lead == "V5":
            assert np.isnan(placed[i]).all()
            continue
        recorded = ~np.isnan(placed[i])
        np.testing.assert_array_equal(recorded, shown[i] != 0)
        np.testing.assert_allclose(placed[i, recorded], as_truth(signal)[i, recorded], atol=1e-4)


def test_printed_view_of_perfect_traces_matches_the_true_printed_view():
    signal = smooth_ecgs(1, seed=5)[0].astype(np.float32)
    view = digitized_printed_view(place_traces(traces_from(signal), 500))
    np.testing.assert_allclose(view, printed_view(as_truth(signal)[None])[0], atol=1e-4)


def test_lead_snr():
    truth = as_truth(smooth_ecgs(1)[0])
    assert np.isinf(lead_snr(truth, truth)).all()
    assert lead_snr(truth, np.full_like(truth, np.nan)) == pytest.approx(np.zeros(12))
    shifted = truth + 0.3
    assert (lead_snr(truth, shifted) < 10).any()
    assert (lead_snr(truth, shifted, centre=True) > 100).all()
    assert np.isnan(lead_snr(np.full((12, 1000), np.nan), truth)).all()


class StubDigitiser:
    """Behaves like ECG-Digitiser: perfect on type 0001, noisy on 0003, fails on 0004."""

    fs = 500

    def __init__(self, signals):
        self.signals = signals
        self.calls = 0

    def digitize(self, paths, work):
        self.calls += 1
        results = []
        for path in paths:
            ecg, kind = path.stem.rsplit("-", 1)
            traces = traces_from(self.signals[int(ecg)])
            if kind == "0004":
                results.append({"error": "vectorise: ValueError: no lead found"})
                continue
            if kind == "0003":
                rng = np.random.default_rng(0)
                traces = {k: v + rng.normal(0, 0.05, v.shape) for k, v in traces.items()}
            results.append({"traces": traces, "rotation": 0.0, "rescaled": False})
        return results


@pytest.fixture
def fake_competition(tmp_path):
    """Three competition ECGs, each with images of types 0001, 0003 and 0004."""
    from PIL import Image

    comp = tmp_path / "comp"
    signals = dict(zip([301, 302, 303], smooth_ecgs(3, seed=6), strict=True))
    for ecg, signal in signals.items():
        write_competition_ecg(comp / "train", ecg, printout_truth(signal), 500)
        Image.new("RGB", (40, 30)).save(comp / "train" / str(ecg) / f"{ecg}-0004.png")
    pd.DataFrame({"id": list(signals), "fs": 500, "sig_len": 5000}).to_csv(
        comp / "train.csv", index=False
    )
    return comp, signals


def test_digitizing_run_scores_every_image(fake_competition, tmp_path):
    comp, signals = fake_competition
    matches = pd.DataFrame(
        {"id": [301, 302, 303], "ecg_id": [11, 12, 13], "matched": [True, False, True],
         "labelled": True}
    )  # fmt: skip
    matches.to_csv(tmp_path / "matches.csv", index=False)

    out = tmp_path / "out"
    stub = StubDigitiser(signals)
    summary = digitize_competition.main(
        ["--competition-dir", str(comp), "--matches", str(tmp_path / "matches.csv"),
         "--out", str(out), "--batch", "4"],
        digitiser=stub,
    )  # fmt: skip
    images = pd.read_csv(out / "images.csv", dtype={"type": str})
    assert summary["ecgs"] == 2 and len(images) == 6 and stub.calls == 2
    assert set(images["ecg_id"]) == {11, 13}
    by_type = summary["by_type"]
    assert by_type["0001"]["snr_db_median"] > 25
    assert 5 < by_type["0003"]["snr_db_median"] < by_type["0001"]["snr_db_median"]
    assert by_type["0004"]["failed"] == 2 and by_type["0004"]["snr_db_median"] == pytest.approx(0)
    assert by_type["0001"]["leads_found_median"] == 12

    saved = np.load(out / "digitized.npz")
    assert saved["printed"].shape == (6, 12, 250) and saved["placed"].shape == (6, 12, 1000)
    first = images.index[(images["id"] == 301) & (images["type"] == "0001")][0]
    expected = printed_view(as_truth(signals[301])[None])[0]
    np.testing.assert_allclose(saved["printed"][first], expected, atol=1e-4)
    assert json.loads((out / "summary.json").read_text())["failed"] == 2
    assert not (out / "work").exists()


def test_without_matches_every_ecg_is_taken_up_to_the_limit():
    table = pd.DataFrame({"fs": [500, 250, 1000]}, index=pd.Index([5, 6, 7], name="id"))
    chosen = digitize_competition.select_ecgs(table, None, limit=2)
    assert chosen.index.tolist() == [5, 6] and (chosen == -1).all()


class FakeSteps:
    """Stands in for ECG-Digitiser's own functions, with the types they really return."""

    Y_SHIFT_RATIO = {}

    def __init__(self):
        self.vectorised = []

    def get_rotation_angle(self, np_image):
        # Under NumPy 2 the real function returns a float32, or NaN when it finds no lines.
        return np.float32(2.0) if np_image.shape[1] > 100 else np.nan

    def cut_binary(self, mask, image):
        import torch

        # Two 2.5 s leads 100 pixels wide, the 10 s rhythm strip, and a lead not found.
        found = {
            "I": torch.ones(1, 5, 100),
            "II": torch.ones(1, 5, 400),
            "III": torch.ones(1, 5, 100),
            "aVR": None,
        }
        return found, {lead: {"y1": 0} for lead in found}, None

    def vectorise(self, image, mask, y1, sec_per_pixel, mv_per_pixel, ratios, lead):
        import torch

        self.vectorised.append((float(sec_per_pixel), float(mv_per_pixel)))
        length = 5000 if mask.shape[2] > 200 else 1250
        peak = 20.0 if image.shape[2] > 1000 else 0.5  # the photo's traces exceed 10 mV
        return torch.linspace(-peak, peak, length)


class FakePredictor:
    """Writes one lead mask per input image, as nnU-Net's predict_from_files does."""

    def __init__(self):
        self.calls, self.sizes = 0, []

    def predict_from_files(self, inputs, outputs, **options):
        import torch
        from torchvision.io.image import read_image, write_png

        self.calls += 1
        for path in sorted(Path(inputs).glob("*_0000.png")):
            image = read_image(str(path))
            self.sizes.append(tuple(image.shape[1:]))
            mask = torch.zeros((1, *image.shape[1:]), dtype=torch.uint8)
            mask[:, 5:10, 10:50] = 2
            write_png(mask, str(Path(outputs) / path.name.replace("_0000", "")))


def test_digitiser_adapter_straightens_shrinks_and_survives_bad_images(tmp_path):
    pytest.importorskip("torchvision", reason="reading images needs torchvision")
    from PIL import Image

    Image.new("RGB", (4000, 3000), "white").save(tmp_path / "photo.png")
    Image.new("L", (80, 60), 200).save(tmp_path / "grey.png")
    (tmp_path / "broken.png").write_bytes(b"not an image")
    steps, predictor = FakeSteps(), FakePredictor()
    digitiser = digitize_competition.EcgDigitiser(steps, predictor, max_side=2200)
    photo, grey, broken = digitiser.digitize(
        [tmp_path / "photo.png", tmp_path / "grey.png", tmp_path / "broken.png"], tmp_path / "w"
    )
    assert predictor.calls == 1 and predictor.sizes[0] == (1650, 2200)
    assert photo["rotation"] == 2.0 and photo["rotation_found"] and photo["scale"] == 0.55
    assert grey["rotation"] == 0.0 and not grey["rotation_found"]
    assert broken["error"].startswith("prepare:")
    assert set(photo["traces"]) == {"I", "II", "III"} and len(photo["traces"]["II"]) == 5000
    assert photo["rescaled"] and np.nanmax(photo["traces"]["I"]) <= 1
    assert not grey["rescaled"] and grey["traces"]["I"][-1] == pytest.approx(0.5)
    sec_per_pixel, mv_per_pixel = steps.vectorised[0]
    assert sec_per_pixel == pytest.approx(2.5 / 100) and mv_per_pixel == pytest.approx(
        25 * 2.5 / 1000
    )
    assert set(digitiser.seconds) == {"prepare", "segment", "vectorise"}


def test_parts_digitized_separately_merge_into_one_run(fake_competition, tmp_path):
    comp, signals = fake_competition
    base = ["--competition-dir", str(comp), "--batch", "2"]
    whole = digitize_competition.main(
        [*base, "--out", str(tmp_path / "whole")], digitiser=StubDigitiser(signals)
    )
    for part in (0, 1):
        digitize_competition.main(
            [*base, "--parts", "2", "--part", str(part), "--out", str(tmp_path / f"p{part}")],
            digitiser=StubDigitiser(signals),
        )
    merged = digitize_competition.main(
        ["--merge", str(tmp_path / "p0"), str(tmp_path / "p1"), "--out", str(tmp_path / "m")]
    )
    assert merged["ecgs"] == whole["ecgs"] == 3 and merged["digitiser"]["parts"] == 2

    def without_timing(by_type):
        return {kind: {k: v for k, v in s.items() if k != "seconds_per_image"}
                for kind, s in by_type.items()}  # fmt: skip

    assert without_timing(merged["by_type"]) == without_timing(whole["by_type"])

    def ordered(folder):
        images = pd.read_csv(folder / "images.csv", dtype={"type": str})
        order = images.sort_values(["id", "type"]).index
        return images.loc[order].reset_index(drop=True), np.load(folder / "digitized.npz"), order

    a, a_arrays, a_order = ordered(tmp_path / "whole")
    b, b_arrays, b_order = ordered(tmp_path / "m")
    pd.testing.assert_frame_equal(a.drop(columns="seconds"), b.drop(columns="seconds"))
    for key in ("printed", "placed", "snr_db", "snr_db_centred"):
        np.testing.assert_array_equal(a_arrays[key][a_order], b_arrays[key][b_order])
