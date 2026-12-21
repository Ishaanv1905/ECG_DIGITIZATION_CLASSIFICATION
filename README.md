# ECG Digitization Fidelity

[![CI](https://github.com/Ishaanv1905/ECG_DIGITIZATION_CLASSIFICATION/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishaanv1905/ECG_DIGITIZATION_CLASSIFICATION/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**How much digitization error can an ECG classifier tolerate before its diagnoses stop being reliable?**

Many ECGs exist only on paper. Digitizers turn a scan or photo back into a signal, and they are
usually ranked by signal-to-noise ratio (SNR). But a better SNR does not necessarily mean a better
diagnosis: a small error in the wrong place may matter more than a large one elsewhere. This
project measures that link directly.

> **Status: work in progress.** Stages 1 and 2 are complete. Stage 3, on real ECG images, is under
> way; its first results are below.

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
| 2. Controlled errors | Which kinds of signal error hurt diagnosis most? | Done |
| 3. Real images | Does the same hold for scans and phone photos? | In progress |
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

## Stage 2 results

All 2,158 test ECGs, the stage 1 ensemble (clean macro AUROC 0.935), and 1,000 paired bootstrap
resamples per condition.

![Macro AUROC under each error](docs/figures/stage2_auroc_by_family.png)

| Error | Mild | Severe |
|---|---|---|
| Lead misalignment | 0.02 s: 0.871 | 0.5 s: 0.598 |
| Low pass | 20 Hz: 0.926 | 5 Hz: 0.646 |
| Printout layout | | 0.768 |
| Amplitude scale | gain 0.9: 0.932 | gain 0.5: 0.860 |
| Missing segments | 10%: 0.932 | 75%: 0.857 |
| Baseline wander | 0.05 mV: 0.934 | 1 mV: 0.889 |
| White noise | 30 dB: 0.935 | 0 dB: 0.908 |

**SNR is a poor predictor of diagnostic harm.** At an SNR of about 6 dB, losing a quarter of each
lead lowers macro AUROC by 0.011, halving the gain by 0.074 and a 10 Hz low pass by 0.172. Baseline
wander at -13 dB costs 0.046, less than lead shifts of at most 0.02 s at +2.4 dB (0.064).

![Change in macro AUROC against SNR](docs/figures/stage2_auroc_change_vs_snr.png)

- **Timing between leads matters most.** Random shifts of at most two samples (0.02 s) already
  cost 0.064, and 0.05 s costs 0.143.
- **Detail below about 15-20 Hz is essential.** A 20 Hz low pass costs 0.009, but 10 Hz costs
  0.172.
- **Shrinking voltages mostly breaks hypertrophy.** At gain 0.5, hypertrophy AUROC falls from 0.910
  to 0.694 while the other classes lose at most 0.053. Enlarging hurts less: gain 1.25 costs 0.004
  against 0.014 for gain 0.75.
- **A standard printout loses a lot even when traced perfectly.** Keeping only what a 3x4 layout
  shows lowers macro AUROC to 0.768. Part of this may be the model never having seen blanked
  signals in training, rather than lost information.
- **Thresholds suffer more than ranking.** With stage 1's validation thresholds kept, macro F1
  falls from 0.758 to 0.638 at 0 dB white noise, while macro AUROC falls only 0.027.
- **Noise and slow drift are tolerated well.** White noise at 10 dB SNR costs 0.003.

All three seeds behave alike. Six of the 33 conditions, all at the mildest severities, show no
detectable change; the other 27 have a 95% interval that excludes zero. These are single, synthetic errors applied to a model that never saw them during
training. Real digitizers make several errors at once, which stage 3 tests.

## Stage 3 so far: what a printout keeps

Stage 3 uses the 977 ECGs of the Kaggle competition below, each printed in the standard 3x4
layout and photographed or scanned nine ways. Every competition ECG was traced back to its PTB-XL
record by signal correlation: 885 match with a correlation of at least 0.95 (median 0.990, while
the next-best record has a median of 0.41), and 865 of those have a diagnosis. The competition's
own signals confirm the layout: each lead covers only its 2.5 s column, and lead II the full 10 s.

Before any image is digitized, the classifier was retrained without all 968 patients whose ECGs
appear in the competition, leaving 16,064 training ECGs (6% fewer). A second, layout-aware model
was trained the same way but only ever shown the 2.5 s of each lead that a printout keeps. Both
are scored on the PTB-XL test split (2,006 ECGs after the exclusion) and on the original signals
of the 865 competition ECGs, which is the best a perfect digitizer could reach. All results are
ensembles of three seeds.

| Model and input | Test split | Competition ECGs |
|---|---|---|
| Plain model, full 10 s signal | 0.935 (0.928-0.942) | 0.941 (0.932-0.950) |
| Plain model, printout with the rest blanked | 0.755 (0.740-0.770) | 0.773 (0.752-0.794) |
| Plain model, the printed 2.5 s per lead | 0.701 (0.687-0.715) | 0.724 (0.704-0.744) |
| **Layout-aware model, the printed 2.5 s per lead** | **0.925 (0.917-0.932)** | **0.928 (0.917-0.939)** |

- **The printout loss in stage 2 came from the model, not from missing information.** Trained on
  what a printout shows, the model loses only 0.010 macro AUROC against the full signal on the
  test split (paired 95% interval -0.013 to -0.007), and 0.013 on the competition ECGs. Against
  the plain model reading the blanked printout, that is a gain of 0.170 (0.156 to 0.185).
- **The loss is spread evenly.** Per-class AUROC of the layout-aware model on the test split is
  at most 0.015 below the full-signal model for every class: normal 0.948, myocardial infarction
  0.925, ST/T change 0.933, conduction disturbance 0.917, hypertrophy 0.901.
- **An unprepared model is also unstable.** On the blanked printout the three plain seeds range
  from 0.679 to 0.781, while the layout-aware seeds lie within 0.002 of each other.

The layout-aware model reached its best validation score in epochs 28 to 30 of 30, so longer
training might narrow the remaining gap. The next step digitizes the competition images and feeds
the traced signals to these models.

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
  competition.py        Kaggle competition data and matching it to PTB-XL
  match_competition.py  command-line entry point for stage 3, step 1
  train_printout_models.py  stage 3, step 2: retraining without competition patients
  digitization.py       placing traced leads on the time grid, and their SNR
  digitize_competition.py   stage 3, step 3: running ECG-Digitiser on the competition images
scripts/
  build_kaggle_notebook.py   packs the package into the Kaggle notebooks
notebooks/              generated Kaggle notebooks
docs/figures/           result figures shown in this README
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
Stage 3 uses the images of the Kaggle competition
[PhysioNet - Digitization of ECG Images](https://www.kaggle.com/competitions/physionet-ecg-image-digitization)
(CC BY 4.0). Its rules do not allow redistributing the data, so no competition images or signals
are included here; the notebooks read them inside Kaggle. The images are digitized with
[ECG-Digitiser](https://github.com/felixkrones/ECG-Digitiser) by Krones et al. (BSD 2-Clause),
the winner of the PhysioNet Challenge 2024, which the notebook installs at a fixed commit.
