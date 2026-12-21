"""Stage 3, step 1: describe the competition data and match its ECGs to PTB-XL records.

python -m ecg_fidelity.match_competition --data-dir data/ptbxl --out results/stage3_matching

Runs on Kaggle with the competition data attached. Reports what the images and signals look
like, which PTB-XL record each ECG came from, and how much training data the classifier keeps
once every matched patient is excluded. The outputs describe competition data record by
record, so they stay out of the repository.
"""

import argparse
import json
import logging
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import competition, ptbxl

log = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--competition-dir", type=Path, help="default: found under /kaggle/input")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ptbxl"))
    parser.add_argument("--out", type=Path, default=Path("results/stage3_matching"))
    parser.add_argument("--min-correlation", type=float, default=0.95)
    parser.add_argument("--limit", type=int, help="use at most this many competition ECGs")
    return parser.parse_args(argv)


def describe_images(train_dir: Path, ids: pd.Index) -> dict:
    """Count image types and record a few image sizes per type."""
    from PIL import Image

    types, sizes = Counter(), {}
    for ecg in ids:
        for path in sorted((train_dir / str(ecg)).glob("*.png")):
            kind = path.stem.rsplit("-", 1)[-1]
            types[kind] += 1
            if len(sizes.setdefault(kind, [])) < 5:
                with Image.open(path) as image:
                    sizes[kind].append(list(image.size))
    return {kind: {"images": types[kind], "example_sizes": sizes[kind]} for kind in sorted(types)}


def read_competition_signals(train_dir: Path, table: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Read every true signal at 100 Hz, and summarise how much of each lead is recorded."""

    def read(ecg):
        paths = sorted((train_dir / str(ecg)).glob("*.csv"))
        if len(paths) != 1:
            raise ValueError(f"expected one CSV in {train_dir / str(ecg)}, found {len(paths)}")
        return competition.read_signal_csv(paths[0])

    with ThreadPoolExecutor(16) as pool:
        raw = list(pool.map(read, table.index))
    signals = np.stack(
        [competition.to_100hz(s, fs) for s, fs in zip(raw, table["fs"], strict=True)]
    )
    recorded = np.array([(~np.isnan(s)).mean(axis=1) for s in raw])
    # Where each lead's recorded stretch begins, to check it is the standard printout column.
    first = np.array(
        [
            [np.argmax(~np.isnan(lead)) / fs for lead in s]
            for s, fs in zip(raw, table["fs"], strict=True)
        ]
    )
    summary = {
        "recorded_fraction_by_lead_median": dict(
            zip(ptbxl.LEADS, np.median(recorded, axis=0).round(3).tolist(), strict=True)
        ),
        "recorded_start_s_by_lead_median": dict(
            zip(ptbxl.LEADS, np.median(first, axis=0).round(2).tolist(), strict=True)
        ),
        "samples_per_lead": sorted({s.shape[1] for s in raw})[:10],
    }
    return signals, summary


def training_sizes(labelled: pd.DataFrame, excluded_patients: set) -> dict:
    """ECGs and patients per split before and after excluding the matched patients."""
    kept = labelled[~labelled["patient_id"].isin(excluded_patients)]
    sizes = {}
    for split in ptbxl.SPLIT_FOLDS:
        before, after = labelled[labelled["split"] == split], kept[kept["split"] == split]
        sizes[split] = {
            "ecgs_before": len(before),
            "ecgs_after": len(after),
            "ecgs_removed": len(before) - len(after),
            "percent_removed": round(100 * (len(before) - len(after)) / len(before), 1),
            "patients_before": before["patient_id"].nunique(),
            "patients_after": after["patient_id"].nunique(),
        }
    return sizes


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    root = args.competition_dir or competition.find_competition_dir()
    table = pd.read_csv(root / "train.csv", index_col="id")
    if args.limit:
        table = table.head(args.limit)
    log.info("competition data at %s: %d ECGs", root, len(table))
    images = describe_images(root / "train", table.index)
    log.info("image types: %s", {kind: v["images"] for kind, v in images.items()})
    queries, signal_summary = read_competition_signals(root / "train", table)
    log.info("recorded fraction by lead: %s", signal_summary["recorded_fraction_by_lead_median"])

    # Every PTB-XL recording is a candidate, including the ones without a diagnosis.
    ptbxl.download_metadata(args.data_dir)
    database = pd.read_csv(args.data_dir / "ptbxl_database.csv", index_col="ecg_id")
    ptbxl.download_signals(args.data_dir, database)
    references = ptbxl.load_signals(args.data_dir, database)
    log.info("matching %d ECGs against %d PTB-XL recordings", len(queries), len(references))
    found = competition.match_to_references(queries, references)

    labelled = ptbxl.load_records(args.data_dir)
    source = database.iloc[found.pop("reference_index")]
    found.index = table.index
    matches = table[["fs", "sig_len"]].join(found)
    matches["ecg_id"] = source.index.to_numpy()
    matches["patient_id"] = source["patient_id"].astype(int).to_numpy()
    matches["strat_fold"] = source["strat_fold"].to_numpy()
    matches["matched"] = matches["correlation"] >= args.min_correlation
    matches["labelled"] = matches["ecg_id"].isin(labelled.index)
    matches.to_csv(args.out / "matches.csv")

    confident = matches[matches["matched"]]
    correlation = matches["correlation"]
    summary = {
        "competition_ecgs": len(table),
        "sampling_rates_hz": dict(Counter(table["fs"].tolist()).most_common(10)),
        "durations_s": sorted(set((table["sig_len"] / table["fs"]).round(2).tolist()))[:10],
        "image_types": images,
        "signals": signal_summary,
        "matching": {
            "min_correlation": args.min_correlation,
            "matched": len(confident),
            "unmatched": len(matches) - len(confident),
            "correlation_quantiles": correlation.quantile([0, 0.01, 0.05, 0.5]).round(4).tolist(),
            "second_correlation_median": float(matches["second_correlation"].median()),
            "gain_quantiles": matches["gain"].quantile([0.05, 0.5, 0.95]).round(3).tolist(),
            "distinct_ptbxl_records": int(confident["ecg_id"].nunique()),
            "distinct_patients": int(confident["patient_id"].nunique()),
            "labelled": int(confident["labelled"].sum()),
            "by_fold": {
                int(k): int(v)
                for k, v in confident["strat_fold"].value_counts().sort_index().items()
            },
        },
        "training_sizes_without_matched_patients": training_sizes(
            labelled, set(confident["patient_id"])
        ),
        "runtime_seconds": round(time.time() - started),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("matched %d of %d ECGs", len(confident), len(matches))
    return summary


if __name__ == "__main__":
    main()
