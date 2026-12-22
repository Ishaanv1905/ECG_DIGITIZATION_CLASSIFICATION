"""Controlled digitization errors applied to clean ECGs.

Each family imitates one way that turning a paper ECG back into a signal can go wrong, at a
severity set by a single number. Every function takes signals shaped (ECGs, leads, samples)
in millivolts and returns a new array; the input is never modified.
"""

from collections.abc import Callable

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .ptbxl import LEADS, SAMPLING_RATE


def white_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add Gaussian noise so that each lead of each ECG has the given signal-to-noise ratio.

    Imitates small, independent tracing errors, such as a trace that jitters by a pixel.
    """
    power = np.mean(np.square(x, dtype=np.float64), axis=2, keepdims=True)
    scale = np.sqrt(power / 10 ** (snr_db / 10))
    return (x + scale * rng.standard_normal(x.shape)).astype(x.dtype)


def baseline_wander(x: np.ndarray, amplitude_mv: float, rng: np.random.Generator) -> np.ndarray:
    """Add a slow drift to each lead: a sine wave of 0.05-0.5 Hz with random phase.

    Imitates a baseline traced from a tilted, curved or creased scan.
    """
    n, leads, samples = x.shape
    t = np.arange(samples) / SAMPLING_RATE
    frequency = rng.uniform(0.05, 0.5, size=(n, leads, 1))
    phase = rng.uniform(0, 2 * np.pi, size=(n, leads, 1))
    return (x + amplitude_mv * np.sin(2 * np.pi * frequency * t + phase)).astype(x.dtype)


def amplitude_scale(x: np.ndarray, factor: float, rng: np.random.Generator) -> np.ndarray:
    """Multiply every voltage by one factor.

    Imitates a misread calibration: the scale between grid squares and millivolts.
    """
    return (x * factor).astype(x.dtype)


def lead_misalignment(x: np.ndarray, max_shift: int, rng: np.random.Generator) -> np.ndarray:
    """Shift each lead in time by a random whole number of samples up to max_shift.

    Imitates leads that are placed slightly out of step with each other. The gap left by
    the shift is filled with the lead's edge value rather than wrapped around.
    """
    n, leads, samples = x.shape
    shifts = rng.integers(-max_shift, max_shift + 1, size=(n, leads, 1))
    index = np.clip(np.arange(samples) - shifts, 0, samples - 1)
    return np.take_along_axis(x, index, axis=2)


def low_pass(x: np.ndarray, cutoff_hz: float, rng: np.random.Generator) -> np.ndarray:
    """Remove detail above the cutoff with a zero-phase 4th-order Butterworth filter.

    Imitates a low-resolution scan or a thick pen trace that blunts sharp QRS peaks.
    """
    sos = butter(4, cutoff_hz, btype="low", fs=SAMPLING_RATE, output="sos")
    return sosfiltfilt(sos, x, axis=2).astype(x.dtype)


def missing_segments(x: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Set one contiguous stretch of each lead, of the given fraction of its length, to zero.

    Imitates a part of a trace that the digitizer lost, for example under a crease or stain.
    """
    n, leads, samples = x.shape
    length = round(fraction * samples)
    starts = rng.integers(0, samples - length + 1, size=(n, leads, 1))
    position = np.arange(samples)
    hidden = (position >= starts) & (position < starts + length)
    return np.where(hidden, 0, x).astype(x.dtype)


# Standard 3x4 printout: four 2.5 s columns, three leads each, plus lead II as a full-length
# rhythm strip along the bottom.
PRINTOUT_COLUMNS = {
    "I": 0, "II": 0, "III": 0,
    "AVR": 1, "AVL": 1, "AVF": 1,
    "V1": 2, "V2": 2, "V3": 2,
    "V4": 3, "V5": 3, "V6": 3,
}  # fmt: skip
RHYTHM_STRIP = "II"


def printout_layout(x: np.ndarray, columns: float, rng: np.random.Generator) -> np.ndarray:
    """Keep only what a standard 3x4 printout shows and set the rest to zero.

    Each lead survives only in its own 2.5 s column; lead II also survives in full, since it
    is printed again as the rhythm strip. A digitizer cannot recover anything else.
    """
    samples = x.shape[2]
    width = samples // int(columns)
    out = np.zeros_like(x)
    for lead_index, lead in enumerate(LEADS):
        if lead == RHYTHM_STRIP:
            out[:, lead_index] = x[:, lead_index]
        else:
            start = PRINTOUT_COLUMNS[lead] * width
            out[:, lead_index, start : start + width] = x[:, lead_index, start : start + width]
    return out


def printed_view(x: np.ndarray, columns: int = 4) -> np.ndarray:
    """Cut each lead down to the 2.5 s it shows on a 3x4 printout, shaped (ECGs, leads, width).

    Leads from different columns come from different moments, so the result is no longer one
    synchronised recording, but every lead keeps its own shape. Lead II uses its first-column
    segment like the others; the rest of its rhythm strip is left out.
    """
    width = x.shape[2] // columns
    out = np.empty((*x.shape[:2], width), dtype=x.dtype)
    for lead_index, lead in enumerate(LEADS):
        start = PRINTOUT_COLUMNS[lead] * width
        out[:, lead_index] = x[:, lead_index, start : start + width]
    return out


Perturbation = Callable[[np.ndarray, float, np.random.Generator], np.ndarray]

# Family -> (function, severities from mild to severe, what the severity number means).
FAMILIES: dict[str, tuple[Perturbation, tuple[float, ...], str]] = {
    "white_noise": (white_noise, (30, 20, 15, 10, 5, 0), "SNR (dB)"),
    "baseline_wander": (baseline_wander, (0.05, 0.1, 0.2, 0.5, 1.0), "amplitude (mV)"),
    "amplitude_scale": (amplitude_scale, (0.5, 0.75, 0.9, 1.1, 1.25, 1.5), "gain factor"),
    "lead_misalignment": (lead_misalignment, (2, 5, 10, 25, 50), "max shift (samples)"),
    "low_pass": (low_pass, (40, 30, 20, 15, 10, 5), "cutoff (Hz)"),
    "missing_segments": (missing_segments, (0.1, 0.25, 0.5, 0.75), "fraction missing"),
    "printout_layout": (printout_layout, (4,), "columns"),
}


def apply(x: np.ndarray, family: str, severity: float, seed: int = 0) -> np.ndarray:
    """Apply one family at one severity, with randomness fixed by family, severity and seed."""
    function, severities, _ = FAMILIES[family]
    stream = (seed, list(FAMILIES).index(family), severities.index(severity))
    return function(x, severity, np.random.default_rng(stream))


def snr_db(clean: np.ndarray, distorted: np.ndarray) -> float:
    """Mean per-lead signal-to-noise ratio of a distorted copy, in decibels.

    This is the per-lead SNR used to score digitizers in the PhysioNet Challenge 2024, so
    a real digitizer's output can be placed on the same axis. Leads with no error are skipped.
    """
    signal = np.sum(np.square(clean, dtype=np.float64), axis=2)
    error = np.sum(np.square(distorted.astype(np.float64) - clean), axis=2)
    valid = (error > 0) & (signal > 0)
    if not valid.any():
        return float("inf")
    return float(np.mean(10 * np.log10(signal[valid] / error[valid])))
