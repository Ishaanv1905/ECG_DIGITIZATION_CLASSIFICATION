"""Baseline classifier: train and evaluate diagnosis from clean PTB-XL signals.

python -m ecg_fidelity.train_classifier --data-dir data/ptbxl --out results/baseline_classifier
"""

import argparse
import json
import logging
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import baselines, ptbxl
from .metrics import best_f1_thresholds, evaluate
from .training import TrainConfig, fit, predict

log = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/ptbxl"))
    parser.add_argument("--out", type=Path, default=Path("results/baseline_classifier"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--limit", type=int, help="use at most this many ECGs per split (smoke test only)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args(argv)
    config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    ptbxl.download_metadata(args.data_dir)
    records = ptbxl.load_records(args.data_dir)
    if args.limit:
        records = ptbxl.subsample(records, args.limit)
    ptbxl.download_signals(args.data_dir, records)
    signals = ptbxl.load_signals(args.data_dir, records)
    labels = records[list(ptbxl.SUPERCLASSES)].to_numpy(dtype=np.float32)
    patients = records["patient_id"].to_numpy()
    rows = {name: np.flatnonzero(records["split"] == name) for name in ptbxl.SPLIT_FOLDS}
    x = {name: signals[index] for name, index in rows.items()}
    y = {name: labels[index] for name, index in rows.items()}
    log.info("ECGs per split: %s", {name: len(index) for name, index in rows.items()})

    # Every model is reduced to probabilities on val and test, then scored identically.
    probabilities = {
        "prevalence": {
            name: baselines.prevalence_baseline(y["train"], len(y[name]))
            for name in ("val", "test")
        }
    }
    log.info("fitting logistic regression baseline")
    features = {name: baselines.handcrafted_features(x[name]) for name in x}
    logistic = baselines.fit_logistic_regression(
        features["train"], y["train"], features["val"], y["val"]
    )
    probabilities["logistic_regression"] = {
        name: logistic.predict_proba(features[name]) for name in ("val", "test")
    }

    history = []
    seed_names = []
    for seed in args.seeds:
        model, seed_history = fit(
            x["train"], y["train"], x["val"], y["val"], config, seed, args.device
        )
        history += seed_history
        torch.save(model.state_dict(), args.out / f"resnet1d_seed{seed}.pt")
        seed_names.append(f"resnet1d_seed{seed}")
        probabilities[seed_names[-1]] = {
            name: predict(model, x[name], config.crop) for name in ("val", "test")
        }
    probabilities["resnet1d_ensemble"] = {
        name: np.mean([probabilities[s][name] for s in seed_names], axis=0)
        for name in ("val", "test")
    }

    log.info("scoring on the test split")
    scores = {}
    for model_name, p in probabilities.items():
        thresholds = best_f1_thresholds(y["val"], p["val"])
        scores[model_name] = evaluate(y["test"], p["test"], patients[rows["test"]], thresholds)
    seed_aurocs = [scores[name]["macro_auroc"] for name in seed_names]

    summary = {
        "smoke_test": args.limit is not None,
        "dataset": "PTB-XL 1.0.3, 100 Hz, diagnostic superclasses (multi-label)",
        "ecgs_per_split": {name: len(index) for name, index in rows.items()},
        "config": asdict(config) | {"seeds": args.seeds},
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name() if args.device == "cuda" else args.device,
        },
        "runtime_seconds": round(time.time() - started),
        "resnet1d_test_macro_auroc_mean": float(np.mean(seed_aurocs)),
        "resnet1d_test_macro_auroc_std": float(np.std(seed_aurocs)),
        "test": scores,
    }
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(history).to_csv(args.out / "history.csv", index=False)
    np.savez_compressed(
        args.out / "predictions.npz",
        **{f"{name}_ecg_id": records.index.to_numpy()[rows[name]] for name in ("val", "test")},
        **{f"{name}_labels": y[name] for name in ("val", "test")},
        **{f"{n}_{m}": p[n].astype(np.float32) for m, p in probabilities.items() for n in p},
    )
    for name, score in scores.items():
        low, high = score["macro_auroc_ci95"]
        log.info("%-20s macro AUROC %.3f (%.3f-%.3f)", name, score["macro_auroc"], low, high)
    return summary


if __name__ == "__main__":
    main()
