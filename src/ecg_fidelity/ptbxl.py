"""PTB-XL: download, labels, splits and signal loading.

Labels are the five diagnostic superclasses and are multi-label: one ECG can show both a
myocardial infarction and a conduction disturbance. Splits are the ones recommended by the
dataset's authors, which never place one patient in two splits.
"""

import ast
import logging
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# PhysioNet's open-data mirror of https://physionet.org/content/ptb-xl/1.0.3/ on AWS S3.
# It serves individual files only: opening this folder URL in a browser shows NoSuchKey.
BASE_URL = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/"
SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
SAMPLING_RATE = 100
N_SAMPLES = 1000
SPLIT_FOLDS = {"train": range(1, 9), "val": (9,), "test": (10,)}


def _fetch(relative_path: str, root: Path, attempts: int = 4) -> None:
    target = root / relative_path
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(BASE_URL + relative_path, timeout=30) as response:
                content = response.read()
            break
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
    # Write then rename, so an interrupted run never leaves a truncated file behind.
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(content)
    partial.replace(target)


def download_metadata(root: Path) -> None:
    for name in ("ptbxl_database.csv", "scp_statements.csv"):
        _fetch(name, root)


def download_signals(root: Path, records: pd.DataFrame, workers: int = 32) -> None:
    """Download the 100 Hz recordings. Files that are already present are skipped."""
    paths = [f"{name}{ext}" for name in records["filename_lr"] for ext in (".hea", ".dat")]
    with ThreadPoolExecutor(workers) as pool:
        for done, _ in enumerate(pool.map(lambda path: _fetch(path, root), paths), start=1):
            if done % 5000 == 0 or done == len(paths):
                log.info("downloaded %d/%d files", done, len(paths))


def superclass_vector(scp_codes: dict[str, float], code_to_class: dict[str, str]) -> np.ndarray:
    """Map a record's SCP codes to a 0/1 vector ordered like ``SUPERCLASSES``."""
    present = {code_to_class[code] for code in scp_codes if code in code_to_class}
    return np.array([name in present for name in SUPERCLASSES], dtype=np.float32)


def load_records(root: Path) -> pd.DataFrame:
    """Return one row per labelled ECG: patient, split, file name and one column per class.

    ECGs without any diagnostic statement are dropped, as in the published PTB-XL benchmark.
    """
    statements = pd.read_csv(root / "scp_statements.csv", index_col=0)
    code_to_class = statements.loc[statements["diagnostic"] == 1, "diagnostic_class"].to_dict()

    raw = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    labels = np.stack(
        [superclass_vector(ast.literal_eval(codes), code_to_class) for codes in raw["scp_codes"]]
    )
    fold_to_split = {fold: split for split, folds in SPLIT_FOLDS.items() for fold in folds}
    records = pd.DataFrame(
        {
            "patient_id": raw["patient_id"].astype(int),
            "split": raw["strat_fold"].map(fold_to_split),
            "filename_lr": raw["filename_lr"],
        }
    )
    records[list(SUPERCLASSES)] = labels
    records = records[labels.any(axis=1)]
    check_no_patient_overlap(records)
    return records


def check_no_patient_overlap(records: pd.DataFrame) -> None:
    splits_per_patient = records.groupby("patient_id")["split"].nunique()
    shared = splits_per_patient[splits_per_patient > 1]
    if len(shared):
        raise ValueError(f"{len(shared)} patients appear in more than one split")


def subsample(records: pd.DataFrame, per_split: int, seed: int = 0) -> pd.DataFrame:
    """Take up to ``per_split`` ECGs from each split, for quick smoke runs."""
    shuffled = records.sample(frac=1, random_state=seed)
    return shuffled.groupby("split").head(per_split).sort_index()


def read_signal(path: Path) -> np.ndarray:
    """Read one WFDB format-16 recording as millivolts, shaped (leads, samples).

    The header supplies lead order, gain and a checksum, and all three are used: a corrupt
    or reordered file raises instead of silently producing a wrong signal.
    """
    header = path.with_name(path.name + ".hea").read_text().splitlines()
    _, n_leads, rate, n_samples = header[0].split()[:4]
    if (int(n_leads), int(rate), int(n_samples)) != (len(LEADS), SAMPLING_RATE, N_SAMPLES):
        raise ValueError(f"{path.name}: unexpected header {header[0]!r}")

    digital = np.fromfile(path.with_name(path.name + ".dat"), dtype="<i2")
    if digital.size != len(LEADS) * N_SAMPLES:
        raise ValueError(f"{path.name}: expected {len(LEADS) * N_SAMPLES} values")
    digital = digital.reshape(N_SAMPLES, len(LEADS)).T

    signal = np.empty(digital.shape, dtype=np.float32)
    for i, (line, expected_lead) in enumerate(zip(header[1:], LEADS, strict=False)):
        _, fmt, gain_spec, _, _, _, checksum, _, lead = line.split()
        if fmt != "16" or lead.upper() != expected_lead:
            raise ValueError(f"{path.name}: unexpected signal line {line!r}")
        if (int(digital[i].sum()) - int(checksum)) % 65536:
            raise ValueError(f"{path.name}: checksum mismatch in lead {lead}")
        gain, baseline = gain_spec.removesuffix("/mV").rstrip(")").split("(")
        signal[i] = (digital[i] - float(baseline)) / float(gain)
    return signal


def load_signals(root: Path, records: pd.DataFrame, workers: int = 16) -> np.ndarray:
    """Read all recordings into one array shaped (records, leads, samples)."""
    signals = np.empty((len(records), len(LEADS), N_SAMPLES), dtype=np.float32)
    with ThreadPoolExecutor(workers) as pool:
        paths = (root / name for name in records["filename_lr"])
        for i, signal in enumerate(pool.map(read_signal, paths)):
            signals[i] = signal
    return signals
