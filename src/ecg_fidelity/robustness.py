"""Simulated digitization errors: how much does each kind lower diagnostic accuracy?

python -m ecg_fidelity.robustness --classifier results/baseline_classifier
    --data-dir data/ptbxl --out results/simulated_errors

Takes the baseline classifier's models, distorts the clean test ECGs with every perturbation
family at every severity, and scores the same models again. Only the test split is used,
and thresholds stay the ones chosen on validation data in training, as a deployed model's would.
"""

import argparse
import json
import logging
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from . import ptbxl
from .metrics import auroc_per_class, bootstrap_macro_auroc_change
from .model import ResNet1d
from .perturbations import FAMILIES, apply, snr_db
from .training import predict

log = logging.getLogger(__name__)

ENSEMBLE = "resnet1d_ensemble"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--classifier", type=Path, default=Path("results/baseline_classifier"),
        help="output folder of train_classifier",
    )  # fmt: skip
    parser.add_argument("--data-dir", type=Path, default=Path("data/ptbxl"))
    parser.add_argument("--out", type=Path, default=Path("results/simulated_errors"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resamples", type=int, default=1000, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=0, help="seed for the random errors")
    parser.add_argument(
        "--limit", type=int, help="use at most this many test ECGs (smoke test only)"
    )
    return parser.parse_args(argv)


def load_models(folder: Path, device: str) -> dict[str, ResNet1d]:
    models = {}
    for path in sorted(folder.glob("resnet1d_seed*.pt")):
        model = ResNet1d()
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        models[path.stem] = model.to(device).eval()
    if not models:
        raise FileNotFoundError(f"no resnet1d_seed*.pt files in {folder}")
    return models


def predict_all(models: dict[str, ResNet1d], x: np.ndarray, crop: int) -> dict[str, np.ndarray]:
    """Probabilities from every model, plus their average as the ensemble."""
    probabilities = {name: predict(model, x, crop) for name, model in models.items()}
    probabilities[ENSEMBLE] = np.mean(list(probabilities.values()), axis=0)
    return probabilities


def score(
    y: np.ndarray,
    probabilities: np.ndarray,
    clean_probabilities: np.ndarray,
    patients: np.ndarray,
    thresholds: np.ndarray,
    resamples: int,
) -> dict:
    auroc = auroc_per_class(y, probabilities)
    clean_auroc = np.nanmean(auroc_per_class(y, clean_probabilities))
    low, high = bootstrap_macro_auroc_change(
        y, clean_probabilities, probabilities, patients, resamples
    )
    f1 = f1_score(y, probabilities >= thresholds, average=None, zero_division=0)
    return {
        "macro_auroc": float(np.nanmean(auroc)),
        "auroc_change": float(np.nanmean(auroc) - clean_auroc),
        "auroc_change_ci_low": low,
        "auroc_change_ci_high": high,
        "macro_f1": float(f1.mean()),
        **{f"auroc_{name}": float(a) for name, a in zip(ptbxl.SUPERCLASSES, auroc, strict=True)},
    }


def evaluate_conditions(
    models: dict[str, ResNet1d],
    x: np.ndarray,
    y: np.ndarray,
    patients: np.ndarray,
    thresholds: dict[str, np.ndarray],
    crop: int,
    seed: int = 0,
    resamples: int = 1000,
    families: dict = FAMILIES,
) -> pd.DataFrame:
    """Score every model on the clean signals and on every family at every severity."""
    clean = predict_all(models, x, crop)
    conditions = [("clean", np.nan)] + [
        (family, severity)
        for family, (_, severities, _) in families.items()
        for severity in severities
    ]
    rows = []
    for family, severity in conditions:
        distorted = x if family == "clean" else apply(x, family, severity, seed)
        probabilities = clean if family == "clean" else predict_all(models, distorted, crop)
        condition_snr = snr_db(x, distorted)
        for name, p in probabilities.items():
            rows.append(
                {"family": family, "severity": severity, "snr_db": condition_snr, "model": name}
                | score(y, p, clean[name], patients, thresholds[name], resamples)
            )
        ensemble = rows[-1]
        log.info(
            "%-18s %-6s SNR %6.1f dB  ensemble AUROC %.3f (change %+.3f)",
            family, severity, condition_snr, ensemble["macro_auroc"], ensemble["auroc_change"],
        )  # fmt: skip
    return pd.DataFrame(rows)


def plot(results: pd.DataFrame, out: Path, smoke_test: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    note = " (smoke test: not meaningful)" if smoke_test else ""
    ensemble = results[results["model"] == ENSEMBLE]
    clean_auroc = ensemble.loc[ensemble["family"] == "clean", "macro_auroc"].item()
    seeds = sorted(set(results["model"]) - {ENSEMBLE})

    families = list(FAMILIES)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharey=True)
    for ax, family in zip(axes.flat, families, strict=False):
        rows = ensemble[ensemble["family"] == family]
        positions = np.arange(len(rows))
        for seed in seeds:
            seed_rows = results[(results["model"] == seed) & (results["family"] == family)]
            ax.plot(positions, seed_rows["macro_auroc"], color="0.75", lw=1)
        error = [
            rows["auroc_change"] - rows["auroc_change_ci_low"],
            rows["auroc_change_ci_high"] - rows["auroc_change"],
        ]
        ax.errorbar(positions, rows["macro_auroc"], yerr=error, marker="o", capsize=3)
        ax.axhline(clean_auroc, ls="--", color="k", lw=1)
        ax.set_xticks(positions, [f"{s:g}" for s in rows["severity"]])
        ax.set_title(family.replace("_", " "))
        ax.set_xlabel(FAMILIES[family][2])
    for ax in axes.flat[len(families) :]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("test macro AUROC")
    fig.suptitle(
        "Ensemble macro AUROC under each error, with a 95% interval on the change from clean "
        f"(dashed). Grey: single seeds.{note}"
    )
    fig.tight_layout()
    fig.savefig(out / "auroc_by_family.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for family in families:
        rows = ensemble[ensemble["family"] == family]
        # Markers only: amplitude scaling reaches the same SNR from both directions.
        ax.plot(rows["snr_db"], rows["auroc_change"], "o", label=family.replace("_", " "))
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("signal-to-noise ratio of the distorted ECG (dB)")
    ax.set_ylabel("change in ensemble macro AUROC")
    ax.set_title(f"Equal SNR does not mean equal harm{note}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "auroc_change_vs_snr.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    trained = json.loads((args.classifier / "metrics.json").read_text())
    saved = np.load(args.classifier / "predictions.npz")
    test_ids = saved["test_ecg_id"]
    if args.limit:
        test_ids = test_ids[: args.limit]

    ptbxl.download_metadata(args.data_dir)
    records = ptbxl.load_records(args.data_dir).loc[test_ids]
    if not (records["split"] == "test").all():
        raise ValueError("the classifier's test ECGs are not all in the test split")
    ptbxl.download_signals(args.data_dir, records)
    x = ptbxl.load_signals(args.data_dir, records)
    y = records[list(ptbxl.SUPERCLASSES)].to_numpy(dtype=np.float32)
    if not np.array_equal(y, saved["test_labels"][: len(y)]):
        raise ValueError("labels differ from the ones the classifier was scored on")
    patients = records["patient_id"].to_numpy()

    models = load_models(args.classifier, args.device)
    names = [*models, ENSEMBLE]
    thresholds = {
        name: np.array(
            [trained["test"][name]["per_class"][c]["threshold"] for c in ptbxl.SUPERCLASSES]
        )
        for name in names
    }
    crop = trained["config"]["crop"]

    # The models must reproduce their own saved test predictions before anything is distorted.
    clean = predict_all(models, x, crop)
    reproduction_error = max(
        float(np.abs(clean[name] - saved[f"test_{name}"][: len(y)]).max()) for name in names
    )
    log.info("largest difference from saved predictions: %.2e", reproduction_error)
    if reproduction_error > 1e-2:
        raise ValueError("models do not reproduce their saved predictions; check --classifier")

    results = evaluate_conditions(
        models, x, y, patients, thresholds, crop, args.seed, args.resamples
    )
    results.to_csv(args.out / "robustness.csv", index=False)
    smoke_test = bool(trained["smoke_test"] or args.limit)
    plot(results, args.out, smoke_test)
    summary = {
        "smoke_test": smoke_test,
        "classifier": str(args.classifier),
        "test_ecgs": len(y),
        "error_seed": args.seed,
        "bootstrap_resamples": args.resamples,
        "families": {
            family: {"severities": list(severities), "unit": unit}
            for family, (_, severities, unit) in FAMILIES.items()
        },
        "reproduction_max_abs_difference": reproduction_error,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": args.device,
        },
        "runtime_seconds": round(time.time() - started),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    return results


if __name__ == "__main__":
    main()
