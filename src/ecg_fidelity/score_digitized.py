"""Real-image evaluation: how well do the classifiers do on ECGs read back from images?

python -m ecg_fidelity.score_digitized --digitized results/digitized_images
    --models results/printout_models --matches results/record_matching/matches.csv
    --data-dir data/ptbxl --out results/digitized_scores

Takes the traces ECG-Digitiser read from every competition image (digitize_competition)
and the models trained without the competition's patients (train_printout_models), and
scores the models on the traces, image type by image type. Each score is paired with the
same models' score on the true PTB-XL signals of the same ECGs, which is what a perfect
digitizer would reach, so the difference is the cost of digitizing alone.

Each model reads the traces in two ways: as traced, and with each lead's median removed,
since a digitizer often places a trace at the wrong height. Everything runs on a CPU.
"""

import argparse
import json
import logging
import platform
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from . import ptbxl
from .competition import IMAGE_TYPES
from .digitization import remove_baseline
from .metrics import auroc_per_class, bootstrap_macro_auroc, bootstrap_macro_auroc_change
from .model import ResNet1d
from .perturbations import printed_view
from .train_printout_models import LAYOUT, STANDARD, model_inputs
from .training import predict

log = logging.getLogger(__name__)

# Condition -> (model kind, input built from the traces, reference input from training). The
# reference is the same models on the true signal of the same ECG, cut the same way.
CONDITIONS = {
    "layout_aware/as_traced": (LAYOUT, "printed_view", "printed_view"),
    "layout_aware/baseline_corrected": (LAYOUT, "printed_view_corrected", "printed_view"),
    "standard/as_traced": (STANDARD, "full_grid", "printout_zeroed"),
    "standard/baseline_corrected": (STANDARD, "full_grid_corrected", "printout_zeroed"),
}
ALL_TYPES = "all"
# Pooled groups split by whether ECG-Digitiser squeezed the image into -1..1 mV, which it
# does whenever any traced value is beyond 10 mV.
RESCALED, NOT_RESCALED = "all_rescaled", "all_not_rescaled"
# Below this many ECGs an AUROC says little, so figures are marked as a trial run.
FEW_ECGS = 100


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--digitized", type=Path, default=Path("results/digitized_images"))
    parser.add_argument("--models", type=Path, default=Path("results/printout_models"))
    parser.add_argument("--matches", type=Path, default=Path("results/record_matching/matches.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/ptbxl"))
    parser.add_argument(
        "--simulated-errors", type=Path, default=Path("results/simulated_errors/robustness.csv"),
        help="simulated-error results to draw for comparison; skipped if missing",
    )  # fmt: skip
    parser.add_argument("--out", type=Path, default=Path("results/digitized_scores"))
    parser.add_argument("--resamples", type=int, default=1000, help="bootstrap resamples")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--skip-check", action="store_true",
        help="do not check that the models reproduce their saved predictions (needs PTB-XL)",
    )  # fmt: skip
    return parser.parse_args(argv)


def load_models(folder: Path, kind: str, device: str) -> list[ResNet1d]:
    models = []
    for path in sorted(folder.glob(f"{kind}_seed*.pt")):
        model = ResNet1d()
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        models.append(model.to(device).eval())
    if not models:
        raise FileNotFoundError(f"no {kind}_seed*.pt files in {folder}")
    return models


def ensemble(models: list[ResNet1d], x: np.ndarray, crop: int) -> np.ndarray:
    return np.mean([predict(model, x, crop) for model in models], axis=0)


def trace_inputs(printed: np.ndarray, placed: np.ndarray) -> dict[str, np.ndarray]:
    """The model inputs built from traces, shaped (images, leads, samples) with no NaN.

    ``placed`` is each image's traces on the 10 s grid with NaN where nothing was traced;
    ``printed`` is its printed view as digitize_competition saved it, with those gaps already
    at 0 mV.
    Medians are taken over traced samples only, and gaps become 0 mV afterwards.
    """
    placed = placed.astype(np.float32)
    gaps = np.isnan(printed_view(placed))
    return {
        "printed_view": printed,
        "printed_view_corrected": np.nan_to_num(remove_baseline(np.where(gaps, np.nan, printed))),
        "full_grid": np.nan_to_num(placed),
        "full_grid_corrected": np.nan_to_num(remove_baseline(placed)),
    }


def predict_traces(
    models: dict[str, list[ResNet1d]],
    printed: np.ndarray,
    placed: np.ndarray,
    crop: int,
    chunk: int = 1024,
) -> dict[str, np.ndarray]:
    """Ensemble probabilities for every condition, building inputs a chunk at a time."""
    out = {name: [] for name in CONDITIONS}
    for start in range(0, len(printed), chunk):
        rows = slice(start, start + chunk)
        inputs = trace_inputs(printed[rows], placed[rows])
        for name, (kind, input_name, _) in CONDITIONS.items():
            out[name].append(ensemble(models[kind], inputs[input_name], crop))
        log.info("predicted %d/%d images", min(start + chunk, len(printed)), len(printed))
    return {name: np.concatenate(parts) for name, parts in out.items()}


def check_reproduction(
    models: dict[str, list[ResNet1d]],
    saved,
    data_dir: Path,
    ecg_ids: np.ndarray,
    crop: int,
) -> float:
    """Largest difference between the models' predictions now and those saved in training.

    Recomputed from the PTB-XL signals, so wrong or mismatched weights fail loudly here
    instead of quietly shifting every score.
    """
    ptbxl.download_metadata(data_dir)
    records = ptbxl.load_records(data_dir).loc[ecg_ids]
    ptbxl.download_signals(data_dir, records)
    inputs = model_inputs(ptbxl.load_signals(data_dir, records))
    rows = pd.Index(saved["competition_ecg_id"]).get_indexer(ecg_ids)
    differences = []
    for kind, ref in sorted({(kind, ref) for kind, _, ref in CONDITIONS.values()}):
        now = ensemble(models[kind], inputs[ref], crop)
        differences.append(np.abs(now - saved[f"competition_{kind}_{ref}"][rows]).max())
    return float(max(differences))


def join_images(images: pd.DataFrame, matches: pd.DataFrame, saved_ids: np.ndarray):
    """Attach each image's PTB-XL ecg_id and patient, keeping confidently matched ECGs only.

    The ecg_id is taken from the matches rather than from the digitizer's output, so runs
    made without ``--matches`` (where it is -1) can be scored too.
    """
    confident = matches[matches["matched"] & matches["labelled"]].set_index("id")
    keep = images["id"].isin(confident.index) & images["id"].map(confident["ecg_id"]).isin(
        saved_ids
    )
    joined = images.assign(
        ecg_id=images["id"].map(confident["ecg_id"]),
        patient_id=images["id"].map(confident["patient_id"]),
    )
    return joined[keep], int((~keep).sum())


def score_group(
    y: np.ndarray,
    probabilities: np.ndarray,
    reference: np.ndarray,
    patients: np.ndarray,
    thresholds: np.ndarray,
    resamples: int,
) -> dict:
    auroc = auroc_per_class(y, probabilities)
    reference_auroc = float(np.nanmean(auroc_per_class(y, reference)))
    low, high = bootstrap_macro_auroc(y, probabilities, patients, resamples)
    change_low, change_high = bootstrap_macro_auroc_change(
        y, reference, probabilities, patients, resamples
    )
    f1 = f1_score(y, probabilities >= thresholds, average=None, zero_division=0)
    return {
        "macro_auroc": float(np.nanmean(auroc)),
        "macro_auroc_ci_low": low,
        "macro_auroc_ci_high": high,
        "reference_macro_auroc": reference_auroc,
        "auroc_change": float(np.nanmean(auroc)) - reference_auroc,
        "auroc_change_ci_low": change_low,
        "auroc_change_ci_high": change_high,
        "macro_f1": float(f1.mean()),
        **{f"auroc_{name}": float(a) for name, a in zip(ptbxl.SUPERCLASSES, auroc, strict=True)},
    }


def score_all(
    images: pd.DataFrame,
    probabilities: dict[str, np.ndarray],
    references: dict[str, np.ndarray],
    y: np.ndarray,
    thresholds: dict[str, np.ndarray],
    resamples: int,
) -> pd.DataFrame:
    """One row per image type and condition, plus pooled groups.

    The pooled groups are every image ("all"), and every image split by whether the
    digitizer rescaled it.
    """
    types = sorted(images["type"].unique())
    rescaled = images["rescaled"].to_numpy(bool)
    groups = [(kind, (images["type"] == kind).to_numpy()) for kind in types]
    groups += [
        (ALL_TYPES, np.ones(len(images), dtype=bool)),
        (RESCALED, rescaled),
        (NOT_RESCALED, ~rescaled),
    ]
    groups = [(group, mask) for group, mask in groups if mask.any()]
    rows = []
    for group, mask in groups:
        part = images[mask]
        for name in CONDITIONS:
            snr = "snr_db_centred" if name.endswith("baseline_corrected") else "snr_db"
            rows.append(
                {
                    "type": group,
                    "condition": name,
                    "images": int(mask.sum()),
                    "ecgs": int(part["ecg_id"].nunique()),
                    "failed": int(part["failed"].sum()),
                    "snr_db_median": float(part[snr].median()),
                }
                | score_group(
                    y[mask],
                    probabilities[name][mask],
                    references[name][mask],
                    part["patient_id"].to_numpy(),
                    thresholds[name],
                    resamples,
                )  # fmt: skip
            )
            log.info(
                "%-16s %-31s SNR %6.1f dB  AUROC %.3f vs %.3f on true signals (change %+.3f)",
                group, name, rows[-1]["snr_db_median"], rows[-1]["macro_auroc"],
                rows[-1]["reference_macro_auroc"], rows[-1]["auroc_change"],
            )  # fmt: skip
    return pd.DataFrame(rows)


def plot(scores: pd.DataFrame, simulated: pd.DataFrame | None, out: Path, trial: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    note = " (trial run: too few ECGs to be meaningful)" if trial else ""
    by_type = scores[~scores["type"].isin([ALL_TYPES, RESCALED, NOT_RESCALED])]
    present = set(by_type["type"])
    types = [kind for kind in IMAGE_TYPES if kind in present] + sorted(present - set(IMAGE_TYPES))
    labels = [textwrap.fill(f"{IMAGE_TYPES.get(kind, kind)} ({kind})", 15) for kind in types]
    positions = np.arange(len(types))

    fig, axes = plt.subplots(2, 1, figsize=(13, 10), sharey=True)
    panels = {
        LAYOUT: "layout-aware model, printed 2.5 s per lead",
        STANDARD: "standard model, 10 s grid",
    }
    for ax, (kind, title) in zip(axes, panels.items(), strict=True):
        names = [name for name, (k, _, _) in CONDITIONS.items() if k == kind]
        for offset, name in zip((-0.15, 0.15), names, strict=True):
            rows = by_type[by_type["condition"] == name].set_index("type").loc[types]
            error = [
                rows["macro_auroc"] - rows["macro_auroc_ci_low"],
                rows["macro_auroc_ci_high"] - rows["macro_auroc"],
            ]
            label = "baseline corrected" if name.endswith("baseline_corrected") else "as traced"
            ax.errorbar(positions + offset, rows["macro_auroc"], yerr=error, fmt="o",
                        capsize=3, label=label)  # fmt: skip
        reference = by_type[by_type["condition"] == names[0]].set_index("type").loc[types]
        ax.plot(positions, reference["reference_macro_auroc"], "k_", ms=20, mew=2,
                label="true signal (perfect digitizer)")  # fmt: skip
        ax.axhline(0.5, color="0.6", lw=1, ls=":")
        ax.set_xticks(positions, labels, fontsize=8)
        ax.set_xlabel("competition image type")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel("macro AUROC (95% interval)")
    fig.suptitle(f"Classifiers on ECG-Digitiser traces, by image type{note}")
    fig.tight_layout()
    fig.savefig(out / "auroc_by_image_type.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    if simulated is not None:
        controlled = simulated[
            simulated["model"].eq("resnet1d_ensemble") & simulated["family"].ne("clean")
        ]
        controlled = controlled[np.isfinite(controlled["snr_db"])]
        ax.plot(controlled["snr_db"], controlled["auroc_change"], "o", color="0.8",
                label="simulated errors (PTB-XL test, full 10 s)")  # fmt: skip
    # The layout-aware model only: it is the one that reaches the perfect-digitizer score.
    for name in [name for name, (kind, _, _) in CONDITIONS.items() if kind == LAYOUT]:
        rows = by_type[by_type["condition"] == name]
        error = [
            rows["auroc_change"] - rows["auroc_change_ci_low"],
            rows["auroc_change_ci_high"] - rows["auroc_change"],
        ]
        label = "layout-aware model, " + name.split("/")[1].replace("_", " ")
        handle = ax.errorbar(rows["snr_db_median"], rows["auroc_change"], yerr=error, fmt="o",
                             capsize=2, label=label)  # fmt: skip
        if name == "layout_aware/as_traced":
            for _, row in rows.iterrows():
                where = (row["snr_db_median"], row["auroc_change"])
                ax.annotate(IMAGE_TYPES.get(row["type"], row["type"]), where, fontsize=7,
                            xytext=(4, 4), textcoords="offset points",
                            color=handle[0].get_color())  # fmt: skip
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("median SNR of the traces against the true signal (dB)")
    ax.set_ylabel("change in macro AUROC from the true signal")
    ax.set_title(f"Real digitization errors next to simulated ones{note}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "auroc_change_vs_snr.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    metrics = json.loads((args.models / "metrics.json").read_text())
    saved = np.load(args.models / "predictions.npz")
    crop = metrics["config"]["crop"]
    saved_ids = saved["competition_ecg_id"]

    images = pd.read_csv(args.digitized / "images.csv", dtype={"type": str})
    digitized = np.load(args.digitized / "digitized.npz")
    if len(digitized["printed"]) != len(images):
        raise ValueError("images.csv and digitized.npz describe different numbers of images")
    images, dropped = join_images(images, pd.read_csv(args.matches), saved_ids)
    if dropped:
        log.info("left out %d images whose ECG is not a confident, labelled match", dropped)
    keep = images.index.to_numpy()
    images = images.reset_index(drop=True)
    rows = pd.Index(saved_ids).get_indexer(images["ecg_id"])
    y = saved["competition_labels"][rows]

    models = {kind: load_models(args.models, kind, args.device) for kind in (STANDARD, LAYOUT)}
    reproduction = None
    if not args.skip_check:
        reproduction = check_reproduction(
            models, saved, args.data_dir, images["ecg_id"].unique(), crop
        )
        log.info("largest difference from saved predictions: %.2e", reproduction)
        if reproduction > 1e-2:
            raise ValueError("models do not reproduce their saved predictions; check --models")

    probabilities = predict_traces(
        models, digitized["printed"][keep], digitized["placed"][keep], crop
    )
    references, thresholds = {}, {}
    for name, (kind, _, ref) in CONDITIONS.items():
        references[name] = saved[f"competition_{kind}_{ref}"][rows]
        per_class = metrics["ensemble"]["competition"][f"{kind}/{ref}"]["per_class"]
        thresholds[name] = np.array([per_class[c]["threshold"] for c in ptbxl.SUPERCLASSES])

    scores = score_all(images, probabilities, references, y, thresholds, args.resamples)
    scores.to_csv(args.out / "scores.csv", index=False)
    trial = images["ecg_id"].nunique() < FEW_ECGS
    simulated = pd.read_csv(args.simulated_errors) if args.simulated_errors.exists() else None
    plot(scores, simulated, args.out, trial)
    np.savez_compressed(
        args.out / "predictions.npz",
        id=images["id"].to_numpy(),
        type=images["type"].to_numpy(),
        ecg_id=images["ecg_id"].to_numpy(),
        **{name.replace("/", "_"): p.astype(np.float32) for name, p in probabilities.items()},
    )
    digitiser = json.loads((args.digitized / "summary.json").read_text())["digitiser"]
    summary = {
        "trial_run": bool(trial),
        "digitiser": digitiser,
        "images": len(images),
        "ecgs": int(images["ecg_id"].nunique()),
        "images_left_out": dropped,
        "conditions": {
            name: {"model": kind, "input": i, "reference_input": ref}
            for name, (kind, i, ref) in CONDITIONS.items()
        },
        "thresholds": "chosen on PTB-XL validation data in training, per model and input",
        "reproduction_max_abs_difference": reproduction,
        "bootstrap_resamples": args.resamples,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": args.device,
        },
        "runtime_seconds": round(time.time() - started),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    return scores


if __name__ == "__main__":
    main()
