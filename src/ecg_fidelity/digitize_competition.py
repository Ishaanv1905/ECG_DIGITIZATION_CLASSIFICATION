"""Digitization: read the competition images with ECG-Digitiser and score the traces.

python -m ecg_fidelity.digitize_competition --digitiser-dir ECG-Digitiser
    --matches results/record_matching/matches.csv --out results/digitized_images

Runs on Kaggle with a GPU and the competition data attached. ECG-Digitiser (Krones et al.,
winner of the PhysioNet Challenge 2024, BSD-2 licence) is used as published: its pretrained
segmentation model and its own steps for rotation and vectorisation. This module only feeds
it images in batches, so the model is loaded once instead of once per image.

For every image it saves the traced signal on the 10 s, 100 Hz grid, the printed view the
layout-aware classifier reads, and the per-lead SNR against the competition's true signal.
The outputs describe competition data image by image, so they stay out of the repository.
"""

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import competition
from .digitization import digitized_printed_view, lead_snr, place_traces
from .ptbxl import LEADS

log = logging.getLogger(__name__)

DIGITISER_COMMIT = "e6f62aa776f105e4c7b04f21669da4d4f0df370b"
MODEL_PATH = "models/M3/nnUNet_results/Dataset500_Signals/nnUNetTrainer__nnUNetPlans__2d"


class EcgDigitiser:
    """ECG-Digitiser's pipeline, run on batches of images.

    Each image is rotated by the angle its Hough-line step finds, segmented into the twelve
    leads by its nnU-Net model, and each lead's mask is turned into a trace in millivolts at
    500 Hz by its vectorise step. The steps between segmentation and vectorisation follow its
    ``src/run/digitize.py`` line by line. Three changes make it run here:

    - Grey or RGBA images are read as RGB, the format the segmentation model expects.
    - Images larger than ``max_side`` pixels are first shrunk to it. The model was trained on
      pages of about 2200 x 1700 pixels, and the vectorise step measures time and voltage from
      the traces' own size, so shrinking a phone photo changes no unit.
    - If the Hough step finds no grid lines, the image is left unrotated instead of being
      rotated by NaN degrees, and its angle is cast to float for current NumPy versions.
    """

    fs = 500

    def __init__(self, steps, predictor, workers: int = 2, max_side: int | None = 2200):
        self.steps = steps
        self.predictor = predictor
        self.workers = workers
        self.max_side = max_side
        self.seconds = {"prepare": 0.0, "segment": 0.0, "vectorise": 0.0}

    @classmethod
    def load(cls, repo: Path, device: str, mirroring: bool = True, **options) -> "EcgDigitiser":
        import torch

        sys.path.insert(0, str(repo))
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        from src.run import digitize  # ECG-Digitiser's own module

        predictor = nnUNetPredictor(
            use_mirroring=mirroring, device=torch.device(device), allow_tqdm=False
        )
        predictor.initialize_from_trained_model_folder(
            str(repo / MODEL_PATH), use_folds=("all",), checkpoint_name="checkpoint_final.pth"
        )
        return cls(digitize, predictor, **options)

    def prepare(self, path: Path):
        """Read, shrink and straighten one image. Returns the image and its rotation info."""
        from torchvision.io.image import ImageReadMode, read_image
        from torchvision.transforms.functional import resize, rotate

        image = read_image(str(path), ImageReadMode.RGB)
        scale = 1.0
        if self.max_side and max(image.shape[1:]) > self.max_side:
            scale = self.max_side / max(image.shape[1:])
            size = [round(side * scale) for side in image.shape[1:]]
            image = resize(image, size, antialias=True)
        angle = self.steps.get_rotation_angle(image.permute(1, 2, 0).numpy().astype(np.uint8))
        found = bool(np.isfinite(angle))
        angle = float(angle) if found else 0.0
        info = {"rotation": angle, "rotation_found": found, "scale": scale}
        return rotate(image, angle), info

    def digitize(self, paths: list[Path], work: Path) -> list[dict]:
        """Return per image its rotation info and either {"traces", "rescaled"} or {"error"}."""
        from torchvision.io.image import read_image, write_png

        inputs, outputs = work / "in", work / "out"
        for folder in (inputs, outputs):
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
        results, prepared = [{} for _ in paths], {}
        started = time.time()
        for i, path in enumerate(paths):
            try:
                prepared[i], results[i] = self.prepare(path)
                write_png(prepared[i], str(inputs / f"img{i:05d}_0000.png"), compression_level=1)
            except Exception as error:  # one bad image must not stop the run
                results[i]["error"] = f"prepare: {type(error).__name__}: {error}"
                prepared.pop(i, None)
        self.seconds["prepare"] += time.time() - started

        started = time.time()
        if prepared:
            self.predictor.predict_from_files(
                str(inputs), str(outputs), save_probabilities=False, overwrite=True,
                num_processes_preprocessing=self.workers,
                num_processes_segmentation_export=self.workers,
            )  # fmt: skip
        self.seconds["segment"] += time.time() - started

        started = time.time()
        for i, image in prepared.items():
            try:
                mask = read_image(str(outputs / f"img{i:05d}.png"))
                results[i] |= self._vectorise(image, mask)
            except Exception as error:
                results[i]["error"] = f"vectorise: {type(error).__name__}: {error}"
        self.seconds["vectorise"] += time.time() - started
        return results

    def _vectorise(self, image, mask) -> dict:
        steps = self.steps
        masks, positions, _ = steps.cut_binary(mask, image)
        widths = [m.shape[2] for m in masks.values() if m is not None]
        if not widths:
            raise ValueError("no lead found")
        median = np.median(widths)
        sec_per_pixel = 2.5 / np.mean([w for w in widths if w < 2 * median])
        mm_per_pixel = 25 * sec_per_pixel
        sec_per_pixel = mm_per_pixel / 25
        mv_per_pixel = mm_per_pixel / 10
        traces = {
            lead.upper(): steps.vectorise(
                image, m, positions[lead]["y1"], sec_per_pixel, mv_per_pixel,
                steps.Y_SHIFT_RATIO, lead,
            ).numpy()
            for lead, m in masks.items()
            if m is not None
        }  # fmt: skip
        # Like the original, squeeze everything into -1..1 mV when any value is beyond 10 mV.
        values = np.concatenate(list(traces.values()))
        low, high = np.nanmin(values), np.nanmax(values)
        rescaled = bool(high > 10 or low < -10)
        if rescaled:
            traces = {lead: (t - low) / (high - low) * 2 - 1 for lead, t in traces.items()}
        return {"traces": traces, "rescaled": rescaled}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--competition-dir", type=Path, help="default: found under /kaggle/input")
    parser.add_argument("--digitiser-dir", type=Path, default=Path("ECG-Digitiser"))
    parser.add_argument(
        "--matches",
        type=Path,
        help="matches.csv from match_competition; digitize only confident matches",
    )
    parser.add_argument("--out", type=Path, default=Path("results/digitized_images"))
    parser.add_argument("--types", nargs="+", help="image types to digitize (default: all)")
    parser.add_argument("--limit", type=int, help="digitize at most this many ECGs")
    parser.add_argument("--batch", type=int, default=32, help="images segmented together")
    parser.add_argument("--no-mirroring", action="store_true", help="skip test-time flips")
    parser.add_argument(
        "--max-side", type=int, default=2200, help="shrink larger images to this; 0 keeps all"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--parts", type=int, default=1, help="split the ECGs into this many parts")
    parser.add_argument("--part", type=int, default=0, help="which part to digitize, from 0")
    parser.add_argument(
        "--merge", type=Path, nargs="+", help="combine the outputs of finished parts into --out"
    )
    return parser.parse_args(argv)


def select_ecgs(table: pd.DataFrame, matches: pd.DataFrame | None, limit: int | None):
    """Competition ECGs to digitize, with their PTB-XL ecg_id (-1 when not matched)."""
    if matches is None:
        chosen = pd.Series(-1, index=table.index, name="ecg_id")
    else:
        confident = matches[matches["matched"] & matches["labelled"]].set_index("id")
        chosen = confident["ecg_id"].astype(int)
    return chosen.head(limit) if limit else chosen


def save(out: Path, rows: list[dict], arrays: dict[str, list]) -> pd.DataFrame:
    images = pd.DataFrame(rows)
    images.to_csv(out / "images.csv", index=False)
    np.savez_compressed(
        out / "digitized.npz",
        printed=np.stack(arrays["printed"]).astype(np.float32),
        placed=np.stack(arrays["placed"]).astype(np.float16),
        snr_db=np.stack(arrays["snr_db"]).astype(np.float32),
        snr_db_centred=np.stack(arrays["snr_db_centred"]).astype(np.float32),
    )
    return images


def describe(images: pd.DataFrame, settings: dict, seconds: dict, ecgs: int, runtime: float):
    return {
        "digitiser": settings,
        "seconds_by_step": {name: round(value) for name, value in seconds.items()},
        "ecgs": ecgs,
        "images": len(images),
        "failed": int(images["failed"].sum()),
        "errors": images.loc[images["failed"], "error"].value_counts().head(10).to_dict(),
        "by_type": summarise(images),
        "runtime_seconds": round(runtime),
    }


def merge(parts: list[Path], out: Path) -> dict:
    """Combine the outputs of runs that each digitized one part of the ECGs."""
    out.mkdir(parents=True, exist_ok=True)
    images = pd.concat(
        [pd.read_csv(part / "images.csv", dtype={"type": str}) for part in parts],
        ignore_index=True,
    )
    loaded = [np.load(part / "digitized.npz") for part in parts]
    arrays = {key: np.concatenate([data[key] for data in loaded]) for key in loaded[0].files}
    images.to_csv(out / "images.csv", index=False)
    np.savez_compressed(out / "digitized.npz", **arrays)
    summaries = [json.loads((part / "summary.json").read_text()) for part in parts]
    seconds = {
        step: sum(s["seconds_by_step"].get(step, 0) for s in summaries)
        for step in summaries[0]["seconds_by_step"]
    }
    summary = describe(
        images,
        summaries[0]["digitiser"] | {"parts": len(parts)},
        seconds,
        sum(s["ecgs"] for s in summaries),
        max(s["runtime_seconds"] for s in summaries),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def summarise(images: pd.DataFrame) -> dict:
    by_type = {}
    for kind, group in images.groupby("type"):
        ok = group[~group["failed"]]
        by_type[str(kind)] = {
            "images": len(group),
            "failed": int(group["failed"].sum()),
            "no_grid_lines_found": int((~group["rotation_found"].astype(bool)).sum()),
            "rescaled": int(ok["rescaled"].sum()),
            "leads_found_median": float(ok["leads_found"].median()) if len(ok) else 0.0,
            "snr_db_median": float(group["snr_db"].median()),
            "snr_db_centred_median": float(group["snr_db_centred"].median()),
            "seconds_per_image": float(group["seconds"].mean()),
        }
    return by_type


def main(argv: list[str] | None = None, digitiser=None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args(argv)
    if args.merge:
        return merge(args.merge, args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    root = args.competition_dir or competition.find_competition_dir()
    table = pd.read_csv(root / "train.csv", index_col="id")
    matches = pd.read_csv(args.matches) if args.matches else None
    ecgs = select_ecgs(table, matches, args.limit).iloc[args.part :: args.parts]
    jobs = [
        (ecg, path.stem.rsplit("-", 1)[-1], path)
        for ecg in ecgs.index
        for path in sorted((root / "train" / str(ecg)).glob("*.png"))
    ]
    if args.types:
        jobs = [job for job in jobs if job[1] in args.types]
    log.info("%d images from %d ECGs to digitize", len(jobs), len(ecgs))
    if digitiser is None:
        digitiser = EcgDigitiser.load(
            args.digitiser_dir, args.device, not args.no_mirroring, max_side=args.max_side
        )

    truths, rows = {}, []
    arrays = {"printed": [], "placed": [], "snr_db": [], "snr_db_centred": []}
    for first in range(0, len(jobs), args.batch):
        batch = jobs[first : first + args.batch]
        batch_started = time.time()
        results = digitiser.digitize([path for _, _, path in batch], args.out / "work")
        seconds = (time.time() - batch_started) / len(batch)
        for (ecg, kind, _), result in zip(batch, results, strict=True):
            if ecg not in truths:
                csv = next((root / "train" / str(ecg)).glob("*.csv"))
                fs = table.loc[ecg, "fs"]
                truths[ecg] = competition.to_100hz(competition.read_signal_csv(csv), fs)
            traces = result.get("traces", {})
            placed = place_traces(traces, digitiser.fs)
            snr = lead_snr(truths[ecg], placed)
            snr_centred = lead_snr(truths[ecg], placed, centre=True)
            arrays["printed"].append(digitized_printed_view(placed))
            arrays["placed"].append(placed)
            arrays["snr_db"].append(snr)
            arrays["snr_db_centred"].append(snr_centred)
            rows.append(
                {
                    "id": ecg, "type": kind, "ecg_id": int(ecgs[ecg]),
                    "failed": "error" in result, "error": result.get("error", ""),
                    "rotation": result.get("rotation", np.nan),
                    "rotation_found": result.get("rotation_found", False),
                    "scale": result.get("scale", np.nan),
                    "rescaled": bool(result.get("rescaled", False)),
                    "leads_found": sum(lead in traces for lead in LEADS),
                    "seconds": seconds,
                    "snr_db": float(np.nanmean(np.minimum(snr, 100))),
                    "snr_db_centred": float(np.nanmean(np.minimum(snr_centred, 100))),
                }
            )  # fmt: skip
        done = first + len(batch)
        remaining = (time.time() - started) / done * (len(jobs) - done)
        log.info(
            "digitized %d/%d images, about %.0f min left; seconds so far: %s",
            done, len(jobs), remaining / 60,
            {k: round(v) for k, v in getattr(digitiser, "seconds", {}).items()},
        )  # fmt: skip
        if (first // args.batch) % 10 == 9:
            save(args.out, rows, arrays)  # keep partial results if the session ends early

    images = save(args.out, rows, arrays)
    shutil.rmtree(args.out / "work", ignore_errors=True)
    settings = {
        "name": "ECG-Digitiser",
        "commit": DIGITISER_COMMIT,
        "model": MODEL_PATH,
        "mirroring": not args.no_mirroring,
        "max_side": args.max_side,
    }
    seconds = getattr(digitiser, "seconds", {})
    summary = describe(images, settings, seconds, len(ecgs), time.time() - started)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("done: %d images, %d failed", len(images), summary["failed"])
    return summary


if __name__ == "__main__":
    main()
