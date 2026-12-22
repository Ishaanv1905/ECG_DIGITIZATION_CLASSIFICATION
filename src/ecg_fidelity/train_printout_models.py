"""Printout-aware training: retrain without the competition's patients, for printed ECGs.

python -m ecg_fidelity.train_printout_models --matches results/record_matching/matches.csv
    --data-dir data/ptbxl --out results/printout_models

Every patient behind a competition ECG is removed from training, validation and test, so the
competition ECGs stay unseen. Two kinds of model are trained: a standard one with the baseline
classifier's recipe, and a layout-aware one that only ever sees the 2.5 s of each lead that
a 3x4 printout shows. Both are scored on the PTB-XL test split and on the PTB-XL signals of
the confidently matched competition ECGs, which is the score a perfect digitizer would reach.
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

from . import ptbxl
from .metrics import (
    best_f1_thresholds,
    bootstrap_macro_auroc_change,
    evaluate,
    macro_auroc,
)
from .perturbations import printed_view, printout_layout
from .training import TrainConfig, fit, predict, random_printed_views

log = logging.getLogger(__name__)

STANDARD, LAYOUT = "standard", "layout_aware"
# Model kind -> the inputs it is scored on. "printout_zeroed" keeps the 10 s signal with the
# unprinted parts set to zero, as in the simulated printout error; "printed_view" keeps only
# the printed 2.5 s.
CONDITIONS = {STANDARD: ("full", "printout_zeroed", "printed_view"), LAYOUT: ("printed_view",)}
# (new, reference) pairs whose difference in macro AUROC gets a paired confidence interval.
COMPARISONS = (
    ((STANDARD, "printout_zeroed"), (STANDARD, "full")),
    ((STANDARD, "printed_view"), (STANDARD, "full")),
    ((LAYOUT, "printed_view"), (STANDARD, "full")),
    ((LAYOUT, "printed_view"), (STANDARD, "printout_zeroed")),
)
EVAL_SETS = ("test", "competition")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matches", type=Path, default=Path("results/record_matching/matches.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/ptbxl"))
    parser.add_argument("--out", type=Path, default=Path("results/printout_models"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument(
        "--jitter", type=int, default=125, help="how far printed windows move in training"
    )
    parser.add_argument("--resamples", type=int, default=1000, help="bootstrap resamples")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--limit", type=int, help="use at most this many ECGs per set (smoke test only)"
    )
    return parser.parse_args(argv)


def select_records(
    records: pd.DataFrame, matches: pd.DataFrame, limit: int | None
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Split labelled PTB-XL records into train, val, test and the competition set.

    Every patient with any competition ECG is excluded, whether or not the match was
    confident: losing a few training ECGs is cheaper than leaking a test patient. Only
    confident matches with a diagnosis form the competition set, so no label rests on a
    doubtful match.
    """
    excluded = set(matches["patient_id"])
    confident = matches[matches["matched"] & matches["labelled"]]
    sets = {
        split: records[(records["split"] == split) & ~records["patient_id"].isin(excluded)]
        for split in ptbxl.SPLIT_FOLDS
    }
    sets["competition"] = records.loc[confident["ecg_id"].unique()]
    if limit:
        sets = {name: rows.sample(min(limit, len(rows)), random_state=0).sort_index()
                for name, rows in sets.items()}  # fmt: skip
    training = set(sets["train"]["patient_id"]) | set(sets["val"]["patient_id"])
    if training & set(sets["competition"]["patient_id"]):
        raise RuntimeError("a competition patient is still in the training data")
    sizes = {
        name: {"ecgs": len(rows), "patients": int(rows["patient_id"].nunique())}
        for name, rows in sets.items()
    }
    sizes["excluded_patients"] = len(excluded)
    return sets, sizes


def model_inputs(x: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "full": x,
        "printout_zeroed": printout_layout(x, 4, np.random.default_rng(0)),
        "printed_view": printed_view(x),
    }


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args(argv)
    config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    ptbxl.download_metadata(args.data_dir)
    records = ptbxl.load_records(args.data_dir)
    matches = pd.read_csv(args.matches)
    sets, sizes = select_records(records, matches, args.limit)
    log.info("sizes after excluding competition patients: %s", sizes)
    every = pd.concat(sets.values())
    ptbxl.download_signals(args.data_dir, every[~every.index.duplicated()])
    x = {name: ptbxl.load_signals(args.data_dir, rows) for name, rows in sets.items()}
    y = {name: rows[list(ptbxl.SUPERCLASSES)].to_numpy(np.float32) for name, rows in sets.items()}
    inputs = {name: model_inputs(signals) for name, signals in x.items() if name != "train"}

    def layout_views(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        return random_printed_views(batch, config.crop, args.jitter, generator)

    # probabilities[kind][input][set] -> one array per seed.
    probabilities = {kind: {i: {} for i in CONDITIONS[kind]} for kind in CONDITIONS}
    history = []
    for kind, augment, val_input in (
        (STANDARD, None, "full"),
        (LAYOUT, layout_views, "printed_view"),
    ):
        for seed in args.seeds:
            log.info("training %s model, seed %d", kind, seed)
            model, seed_history = fit(
                x["train"], y["train"], inputs["val"][val_input], y["val"],
                config, seed, args.device, augment,
            )  # fmt: skip
            history += [row | {"model": kind} for row in seed_history]
            torch.save(model.state_dict(), args.out / f"{kind}_seed{seed}.pt")
            for input_name, by_set in probabilities[kind].items():
                for name in ("val", *EVAL_SETS):
                    p = predict(model, inputs[name][input_name], config.crop)
                    by_set.setdefault(name, []).append(p)

    log.info("scoring")
    ensemble = {
        (kind, i): {name: np.mean(p, axis=0) for name, p in by_set.items()}
        for kind, by_input in probabilities.items()
        for i, by_set in by_input.items()
    }
    results, seed_aurocs, changes = {}, {}, {}
    for name in EVAL_SETS:
        patients = sets[name]["patient_id"].to_numpy()
        results[name], seed_aurocs[name], changes[name] = {}, {}, {}
        for (kind, i), p in ensemble.items():
            thresholds = best_f1_thresholds(y["val"], p["val"])
            results[name][f"{kind}/{i}"] = evaluate(y[name], p[name], patients, thresholds)
            seed_aurocs[name][f"{kind}/{i}"] = [
                macro_auroc(y[name], seed_p) for seed_p in probabilities[kind][i][name]
            ]
        for new, reference in COMPARISONS:
            p_new, p_ref = ensemble[new][name], ensemble[reference][name]
            low, high = bootstrap_macro_auroc_change(
                y[name], p_ref, p_new, patients, args.resamples
            )
            changes[name][f"{'/'.join(new)} vs {'/'.join(reference)}"] = {
                "change": macro_auroc(y[name], p_new) - macro_auroc(y[name], p_ref),
                "ci95": [low, high],
            }

    summary = {
        "smoke_test": args.limit is not None,
        "sizes": sizes,
        "config": asdict(config) | {"seeds": args.seeds, "jitter": args.jitter},
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name() if args.device == "cuda" else args.device,
        },
        "runtime_seconds": round(time.time() - started),
        "ensemble": results,
        "seed_macro_auroc": seed_aurocs,
        "auroc_changes": changes,
    }
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(history).to_csv(args.out / "history.csv", index=False)
    np.savez_compressed(
        args.out / "predictions.npz",
        **{f"{name}_ecg_id": sets[name].index.to_numpy() for name in EVAL_SETS},
        **{f"{name}_labels": y[name] for name in EVAL_SETS},
        **{
            f"{name}_{kind}_{i}": p[name].astype(np.float32)
            for (kind, i), p in ensemble.items()
            for name in EVAL_SETS
        },
    )
    for name in EVAL_SETS:
        for condition, score in results[name].items():
            low, high = score["macro_auroc_ci95"]
            log.info(
                "%-11s %-28s macro AUROC %.3f (%.3f-%.3f)",
                name, condition, score["macro_auroc"], low, high,
            )  # fmt: skip
    return summary


if __name__ == "__main__":
    main()
