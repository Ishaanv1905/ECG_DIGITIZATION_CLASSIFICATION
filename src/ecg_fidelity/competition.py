"""The Kaggle "PhysioNet - Digitization of ECG Images" competition data, and matching it to PTB-XL.

The competition gives each ECG as several images plus its true signal, but no diagnosis. Its
ECGs come from PTB-XL, so each one is matched back to its PTB-XL record by signal correlation,
which supplies the diagnosis and the patient.

The competition rules allow research use but forbid redistributing the data, so nothing
derived from it record by record is ever committed to this repository.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .ptbxl import LEADS, N_SAMPLES, SAMPLING_RATE

SLUG = "physionet-ecg-image-digitization"

# Image type code -> what the competition's data description says the image is, shortened.
# Ordered from the clean render through scans to phone photos.
IMAGE_TYPES = {
    "0001": "clean render",
    "0003": "colour scan",
    "0004": "black-and-white scan",
    "0011": "mouldy print, colour scan",
    "0012": "mouldy print, b/w scan",
    "0005": "phone photo of print",
    "0006": "phone photo of laptop screen",
    "0009": "phone photo, stained and soaked",
    "0010": "phone photo, heavily damaged",
}


def find_competition_dir(root: Path = Path("/kaggle/input")) -> Path:
    """Locate the attached competition data: the folder holding train.csv and train/."""
    for candidate in sorted(root.rglob("train.csv")):
        if (candidate.parent / "train").is_dir():
            return candidate.parent
    raise FileNotFoundError(f"no train.csv next to a train/ folder under {root}")


def read_signal_csv(path: Path) -> np.ndarray:
    """Read one competition signal file as (leads, samples) in the PTB-XL lead order.

    Leads that are not recorded at a given time are NaN. Column names are matched
    case-insensitively, so aVR and AVR are the same lead.
    """
    table = pd.read_csv(path)
    columns = {str(name).strip().upper(): name for name in table.columns}
    missing = [lead for lead in LEADS if lead not in columns]
    if missing:
        raise ValueError(f"{path.name}: no column for {missing}; columns are {list(table.columns)}")
    return np.stack([table[columns[lead]].to_numpy(dtype=np.float64) for lead in LEADS])


def to_100hz(signal: np.ndarray, fs: float) -> np.ndarray:
    """Resample to the first 10 s at 100 Hz, like the PTB-XL recordings used for training.

    A moving average one output sample wide removes detail above 50 Hz before sampling; near
    a gap or an edge it averages the recorded samples it has. Output samples that fall
    between a recorded and a missing input are NaN, and so is time past the end.
    """
    valid = ~np.isnan(signal)
    width = max(int(round(fs / SAMPLING_RATE)), 1)
    kernel = np.ones(width)
    values = np.stack([np.convolve(row, kernel, "same") for row in np.where(valid, signal, 0)])
    counts = np.stack([np.convolve(row, kernel, "same") for row in valid.astype(float)])
    with np.errstate(invalid="ignore", divide="ignore"):
        smoothed = np.where(valid, values / counts, np.nan)

    source_time = np.arange(signal.shape[1]) / fs
    target_time = np.arange(N_SAMPLES) / SAMPLING_RATE
    out = np.full((len(signal), N_SAMPLES), np.nan, dtype=np.float32)
    inside = target_time <= source_time[-1]
    for lead, row in enumerate(smoothed):
        ok = ~np.isnan(row)
        filled = np.interp(target_time[inside], source_time, np.where(ok, row, 0))
        coverage = np.interp(target_time[inside], source_time, ok.astype(float))
        out[lead, inside] = np.where(coverage > 1 - 1e-9, filled, np.nan)
    return out


def _centre(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Subtract each lead's mean over its valid samples and zero the invalid ones."""
    counts = np.maximum(valid.sum(axis=-1, keepdims=True), 1)
    means = np.where(valid, x, 0).sum(axis=-1, keepdims=True) / counts
    return np.where(valid, x - means, 0)


def match_to_references(
    queries: np.ndarray, references: np.ndarray, top_k: int = 20
) -> pd.DataFrame:
    """Find the reference recording each query was taken from.

    queries: (n, leads, samples) with NaN where nothing was recorded.
    references: (m, leads, samples) complete recordings on the same time grid.

    A quick pass on each query's best-covered lead shortlists top_k candidates; they are
    then compared on every recorded sample of every lead. The score is the correlation over
    all leads after removing each lead's mean, so it ignores baseline offsets and units.
    Returns the best and second-best match, their correlations, and the gain that best
    maps the reference onto the query (1.0 when both are in the same units).
    """
    rows = []
    for query in queries:
        valid = ~np.isnan(query)
        lead = int(valid.sum(axis=1).argmax())
        index = np.flatnonzero(valid[lead])
        q = query[lead, index] - query[lead, index].mean()
        r = references[:, lead, index]
        r = r - r.mean(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            quick = r @ q / (np.linalg.norm(r, axis=1) * np.linalg.norm(q))
        shortlist = np.argsort(np.nan_to_num(quick, nan=-np.inf))[::-1][:top_k]

        q_all = _centre(np.nan_to_num(query), valid)
        candidates = _centre(
            references[shortlist], np.broadcast_to(valid, references[shortlist].shape)
        )
        dots = np.einsum("kls,ls->k", candidates, q_all)
        norms = np.sqrt(np.einsum("kls,kls->k", candidates, candidates))
        with np.errstate(invalid="ignore", divide="ignore"):
            correlation = dots / (norms * np.linalg.norm(q_all))
            gain = dots / norms**2
        order = np.argsort(np.nan_to_num(correlation, nan=-np.inf))[::-1]
        best, second = order[0], order[1] if len(order) > 1 else None
        rows.append(
            {
                "reference_index": int(shortlist[best]),
                "correlation": float(correlation[best]),
                "second_correlation": float(correlation[second]) if second is not None else np.nan,
                "gain": float(gain[best]),
                "matched_lead": LEADS[lead],
                "recorded_fraction": float(valid.mean()),
            }
        )
    return pd.DataFrame(rows)
