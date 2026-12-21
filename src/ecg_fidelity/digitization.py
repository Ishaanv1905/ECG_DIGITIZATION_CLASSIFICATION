"""Turn a digitizer's traced leads into the inputs and scores used in this project.

A digitizer returns each lead as a separate trace: 2.5 s for a lead read from its printout
column, 10 s for the rhythm strip. These helpers put every trace back on the 10 s, 100 Hz
time grid at its printed position, cut the printed view the layout-aware model reads, and
measure how close the traces are to the true signal.
"""

import warnings

import numpy as np

from .competition import to_100hz
from .perturbations import PRINTOUT_COLUMNS, printed_view
from .ptbxl import LEADS, N_SAMPLES, SAMPLING_RATE

COLUMN_SECONDS = 2.5


def downsample(trace: np.ndarray, fs: float) -> np.ndarray:
    """Resample one trace to 100 Hz the same way the competition's true signals are."""
    samples = min(int(len(trace) * SAMPLING_RATE / fs), N_SAMPLES)
    return to_100hz(np.asarray(trace, dtype=np.float64)[None], fs)[0, :samples]


def place_traces(traces: dict[str, np.ndarray | None], fs: int) -> np.ndarray:
    """Put each traced lead on the 10 s grid at 100 Hz, shaped (leads, samples).

    A trace longer than 5 s is taken as a rhythm strip starting at 0 s; a shorter one is put
    at the start of its lead's printout column. Time a trace does not cover, and leads the
    digitizer did not find, are NaN.
    """
    out = np.full((len(LEADS), N_SAMPLES), np.nan, dtype=np.float32)
    for index, lead in enumerate(LEADS):
        trace = traces.get(lead)
        if trace is None or len(trace) == 0:
            continue
        trace = downsample(trace, fs)
        long_strip = len(trace) > N_SAMPLES / 2
        start = 0 if long_strip else round(PRINTOUT_COLUMNS[lead] * COLUMN_SECONDS * SAMPLING_RATE)
        end = min(start + len(trace), N_SAMPLES)
        out[index, start:end] = trace[: end - start]
    return out


def digitized_printed_view(placed: np.ndarray) -> np.ndarray:
    """The printed 2.5 s of each lead, as the layout-aware model reads it. Gaps become 0 mV."""
    return printed_view(np.nan_to_num(placed)[None])[0]


def remove_baseline(x: np.ndarray) -> np.ndarray:
    """Subtract each lead's median over the samples it has, along the last axis.

    A digitizer often places a trace at the wrong height, which adds a constant to the whole
    lead. The median of an ECG lead sits close to its isoelectric line, so removing it undoes
    most of that offset without touching the waveform. Missing (NaN) samples stay missing.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # leads with no samples at all
        median = np.nanmedian(x, axis=-1, keepdims=True)
    return x - np.nan_to_num(median)


def lead_snr(truth: np.ndarray, digitized: np.ndarray, centre: bool = False) -> np.ndarray:
    """Per-lead SNR in dB over the samples where the true signal is recorded.

    Samples the digitizer missed count as 0 mV, so a lost lead scores about 0 dB rather than
    being skipped. With ``centre``, each lead's mean is removed from both signals first, which
    ignores a constant baseline offset. Leads with no recorded truth are NaN.
    """
    valid = ~np.isnan(truth)
    t = np.where(valid, truth, 0).astype(np.float64)
    d = np.where(valid, np.nan_to_num(digitized), 0).astype(np.float64)
    counts = valid.sum(axis=1)
    if centre:
        safe = np.maximum(counts, 1)[:, None]
        t = np.where(valid, t - t.sum(axis=1, keepdims=True) / safe, 0)
        d = np.where(valid, d - d.sum(axis=1, keepdims=True) / safe, 0)
    signal = np.square(t).sum(axis=1)
    error = np.square(d - t).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = 10 * np.log10(signal / error)
    return np.where(counts > 0, snr, np.nan)
