# ECG Digitization Fidelity

[![CI](https://github.com/Ishaanv1905/ECG_DIGITIZATION_CLASSIFICATION/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishaanv1905/ECG_DIGITIZATION_CLASSIFICATION/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**How much digitization error can an ECG classifier tolerate before its diagnoses stop being reliable?**

Many ECGs exist only on paper. Digitizers turn a scan or photo back into a signal, and they are
usually ranked by signal-to-noise ratio (SNR). But a better SNR does not necessarily mean a better
diagnosis: a small error in the wrong place may matter more than a large one elsewhere. This
project measures that link directly.

> **Status: work in progress.** The classifier is trained and evaluated (results below). The
> controlled-error study is built and its results will follow.

## Approach

```mermaid
flowchart LR
    A[Original signal] --> C[Classifier]
    A --> B[Controlled errors] --> C
    P[ECG photo or scan] --> D[Digitizer] --> C
    C --> E[Change in diagnostic accuracy]
```

| Stage | Question | Status |
|---|---|---|
| 1. Classifier | How well can we diagnose from the original signals? | Done |
| 2. Controlled errors | Which kinds of signal error hurt diagnosis most? | Built, results pending |
| 3. Real images | Does the same hold for scans and phone photos? | Planned |
| 4. Demo | Can it warn that an image is too poor to trust? | Planned |

## How the classifier is evaluated

- **Data:** [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), 12-lead, 10-second ECGs at
  100 Hz. The 21,388 ECGs with a diagnostic label are used.
- **Labels:** five diagnostic groups: normal, myocardial infarction, ST/T change, conduction
  disturbance and hypertrophy. An ECG can belong to several.
- **Splits:** the dataset's recommended folds (1-8 train, 9 validation, 10 test). No patient
  appears in more than one split.
- **Models:** a 1D residual network trained with three seeds, compared with a prevalence baseline
  and logistic regression on handcrafted features.
- **Metrics:** macro AUROC with a 95% confidence interval that resamples patients, plus AUPRC and
  F1. Model selection and thresholds use validation data only.

## Stage 1 results

Test split: 2,158 ECGs from patients never seen in training. Brackets give a 95% confidence
interval from resampling patients.

| Model | Macro AUROC | Macro AUPRC | Macro F1 |
|---|---|---|---|
| Prevalence (no skill) | 0.500 | 0.259 | 0.401 |
| Logistic regression on handcrafted features | 0.864 (0.853-0.874) | 0.698 | 0.663 |
| ResNet, single model (mean of 3 seeds) | 0.930 (seed std 0.0004) | 0.830 | 0.754 |
| ResNet, ensemble of the 3 seeds | **0.935 (0.927-0.941)** | 0.839 | 0.758 |

Per-class AUROC of the ensemble: normal 0.954, myocardial infarction 0.938, ST/T change 0.941,
conduction disturbance 0.930, hypertrophy 0.910. Hypertrophy is the hardest class and the rarest
(262 test ECGs).

For reference, Strodthoff et al. report 0.930 for a comparable 1D ResNet on the same task and
splits. Training took 17 minutes for all three seeds on one NVIDIA T4 GPU (Kaggle). Every seed
reached its best validation score between epochs 17 and 24 of 30.

## How errors are simulated

Stage 2 distorts the clean test ECGs in seven ways, each at several severities, and scores the
stage 1 models again without retraining them.

| Error | Imitates | Severity |
|---|---|---|
| White noise | small, independent tracing errors | SNR 30 to 0 dB |
| Baseline wander | a baseline traced from a tilted or creased scan | 0.05 to 1 mV drift |
| Amplitude scale | a misread calibration | gain 0.5 to 1.5 |
| Lead misalignment | leads placed out of step with each other | random shifts of up to 0.02-0.5 s |
| Low pass | a low-resolution scan or thick trace | cutoff 40 to 5 Hz |
| Missing segments | part of a trace lost under a crease or stain | 10% to 75% of each lead |
| Printout layout | what a standard 3x4 printout shows: 2.5 s per lead, plus a lead II strip | one level |

Each result reports the change in macro AUROC from the clean signals, with a 95% interval from a
paired patient-level bootstrap, and the SNR of the distorted signals. SNR is the measure
digitizers are usually ranked by, so this shows whether equal SNR means equal harm to diagnosis.

## Getting started

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Ishaanv1905/ECG_DIGITIZATION_CLASSIFICATION.git
cd ECG_DIGITIZATION_CLASSIFICATION
pip install -e ".[dev]"
```

Check the pipeline on a small sample, which runs on a CPU. The scores from this are not meaningful:

```bash
python -m ecg_fidelity.train_classifier --limit 200 --epochs 2 --batch-size 64 --out results/smoke
```

Run the full training, ideally on a GPU:

```bash
python -m ecg_fidelity.train_classifier --out results/stage1
```

Then measure the effect of each error on the trained models. This runs on a CPU:

```bash
python -m ecg_fidelity.robustness --stage1 results/stage1 --out results/stage2
```

The data is downloaded automatically on the first run. To train on a free GPU instead, import
[`notebooks/01_train_classifier_kaggle.ipynb`](notebooks/01_train_classifier_kaggle.ipynb) into
Kaggle. It contains all the code it needs.

## Project structure

```text
src/ecg_fidelity/
  ptbxl.py              download, labels, splits and signal reading
  metrics.py            AUROC, AUPRC, F1 and patient-level confidence intervals
  baselines.py          prevalence and logistic regression
  model.py              1D residual network
  training.py           training loop and windowed inference
  train_classifier.py   command-line entry point for stage 1
  perturbations.py      controlled digitization errors and SNR
  robustness.py         command-line entry point for stage 2
scripts/
  build_kaggle_notebook.py   packs the package into the Kaggle notebook
notebooks/              generated Kaggle notebook
tests/                  unit tests, no dataset needed
```

## Development

```bash
pytest
ruff check . && ruff format .
python scripts/build_kaggle_notebook.py   # after changing anything in src/
```

## Limitations

This is a research project, not a medical device, and must not be used for diagnosis. PTB-XL comes
from a single data source, so results may not carry over to other hospitals or devices.

## License and acknowledgements

Code is released under the [MIT License](LICENSE). PTB-XL is by Wagner et al., published on
PhysioNet under CC BY 4.0, and is downloaded rather than included here. The evaluation setup follows
[Strodthoff et al., "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL"](https://arxiv.org/abs/2004.13701).
