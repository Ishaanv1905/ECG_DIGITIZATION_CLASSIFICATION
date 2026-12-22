# ECG Digitization Fidelity

[![CI](https://github.com/Ishaanv1905/ECG_DIGITIZATION_CLASSIFICATION/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishaanv1905/ECG_DIGITIZATION_CLASSIFICATION/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

**How much error can a digitized ECG contain before a deep-learning diagnosis stops being reliable?**

Millions of electrocardiograms (ECGs) exist only on paper. Software called a *digitizer* can turn a
scan or photo of a paper ECG back into a signal that a diagnostic model can read. Digitizers are
usually ranked by how closely their output matches the true signal (the signal-to-noise ratio, SNR).
This project asks a more practical question: **how much diagnostic accuracy is lost along the way?**
It measures the loss first with errors simulated under control, then end to end on 7,785 real
scans and photos of ECG printouts.

![Diagnostic accuracy on digitized ECGs, by image type](docs/figures/real_images_auroc_by_type.png)

*Diagnostic accuracy (macro AUROC) of two classifiers reading signals that ECG-Digitiser traced
from nine kinds of ECG image. The black bars show the score on the true signal, which is what a
perfect digitizer would achieve.*

## Key findings

- **A good digitizer costs almost no accuracy.** On clean images, a classifier reading the traced
  signal scores 0.928 macro AUROC, the same as on the true signal.
- **Photos are where diagnosis breaks down.** On three of the four photo-sized image types,
  accuracy falls to 0.58-0.69, against 0.93 on the true signal (0.5 is chance).
- **Much of the loss comes from one fixable step.** When any traced value exceeds 10 mV, the
  digitizer rescales the whole ECG into ±1 mV. That happened to 1,825 of the 7,785 images, most of
  them photos, and those images are classified close to chance.
- **Simple baseline correction helps.** Re-centring each traced lead on its median raises accuracy
  across all images from 0.790 to 0.830.
- **The model has to be trained for the paper format.** A standard 12-lead printout shows each lead
  for only 2.5 of its 10 seconds. A model trained on full signals drops from 0.935 to 0.755 when given
  a printout; a *layout-aware* model trained on printout-style input scores 0.925.
- **SNR alone does not predict the damage.** In controlled tests, errors with the same SNR cost
  anywhere from 0.01 to 0.17 macro AUROC. Timing errors between leads and loss of
  high-frequency detail hurt most; noise and slow baseline drift hurt least.

## Key terms

| Term | Meaning |
|---|---|
| 12-lead ECG | A recording of the heart's electrical activity from 12 viewpoints ("leads"), here 10 seconds long. |
| Digitization | Recovering the signal (voltage over time) from an image of an ECG printout. |
| 3x4 printout layout | The standard paper format: four 2.5 s columns of three leads each, plus lead II printed in full along the bottom as a *rhythm strip*. |
| Layout-aware model | A classifier trained only on the 2.5 s of each lead that a printout shows. |
| Standard model | A classifier trained on full 10 s signals, as in most published work. |
| Baseline correction | Subtracting each lead's median voltage, which removes a constant vertical offset in a traced lead. |
| SNR | Signal-to-noise ratio in decibels: how close a signal is to the truth. Higher is better; 0 dB means the error is as large as the signal. |
| Macro AUROC | The area under the ROC curve, averaged over the five diagnostic classes. 1.0 is perfect, 0.5 is chance. |
| Paired bootstrap | A confidence interval for the *difference* between two scores on the same patients, resampling patients rather than ECGs. |

## How the study works

The study has four parts. Each part is one command-line module in `src/ecg_fidelity/`.

```mermaid
flowchart LR
    P[(PTB-XL signals)] --> B[1. Baseline classifier]
    B --> S[2. Simulated<br/>digitization errors]
    K[(Kaggle ECG images)] --> M[Record matching]
    P --> M
    M --> T[3. Printout-aware<br/>training]
    K --> D[Digitization with<br/>ECG-Digitiser]
    M --> D
    T --> E[4. Real-image<br/>evaluation]
    D --> E
```

| Part | Question | Module | Runs on |
|---|---|---|---|
| 1. Baseline classifier | How well can we diagnose from clean signals? | `train_classifier` | GPU |
| 2. Simulated digitization errors | Which kinds of signal error hurt diagnosis most? | `robustness` | CPU |
| 3. Printout-aware training | Can a model diagnose from what a printout shows? | `match_competition`, `train_printout_models` | CPU, GPU |
| 4. Real-image evaluation | How much accuracy survives a real digitizer? | `digitize_competition`, `score_digitized` | GPU, CPU |

Parts 3 and 4 use the images of a Kaggle competition. The images come without diagnoses, so
*record matching* first finds the PTB-XL recording behind each image by signal correlation. The
diagnosis then comes from PTB-XL, and those patients are kept out of training.

## Data and evaluation

- **Signals:** [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), 21,388 labelled 12-lead
  ECGs of 10 s, used at 100 Hz.
- **Labels:** five diagnostic superclasses, multi-label: normal (NORM), myocardial infarction (MI),
  ST/T change (STTC), conduction disturbance (CD) and hypertrophy (HYP).
- **Splits:** PTB-XL's recommended folds: 1-8 train, 9 validation, 10 test. No patient appears in
  more than one split.
- **Images:** the 977 training ECGs of the Kaggle competition
  [PhysioNet - Digitization of ECG Images](https://www.kaggle.com/competitions/physionet-ecg-image-digitization),
  each printed in the 3x4 layout and provided as nine kinds of image.
- **Model:** a 1D residual network (ResNet) trained on random 2.5 s windows, with predictions
  averaged over overlapping windows at test time. Every result is an ensemble of three random seeds.
- **Metrics:** macro AUROC with a 95% confidence interval from a patient-level bootstrap (1,000
  resamples), plus AUPRC and F1. Model selection and F1 thresholds use validation data only.

## Results

### 1. Baseline classifier

Test split: 2,158 ECGs from patients never seen in training.

| Model | Macro AUROC (95% CI) | Macro AUPRC | Macro F1 |
|---|---|---|---|
| Prevalence (no skill) | 0.500 | 0.259 | 0.401 |
| Logistic regression on handcrafted features | 0.864 (0.853-0.874) | 0.698 | 0.663 |
| ResNet, single model (mean of 3 seeds) | 0.930 (seed std 0.0004) | 0.830 | 0.754 |
| **ResNet, ensemble of 3 seeds** | **0.935 (0.927-0.941)** | 0.839 | 0.758 |

Per-class AUROC of the ensemble: NORM 0.954, MI 0.938, STTC 0.941, CD 0.930, HYP 0.910. This matches
the 0.930 that [Strodthoff et al.](https://arxiv.org/abs/2004.13701) report for a comparable 1D
ResNet on the same task and splits. Training all three seeds took 17 minutes on one NVIDIA T4 GPU.

### 2. Simulated digitization errors

The clean test ECGs are distorted in seven ways that imitate digitizer mistakes, each at several
severities, and the baseline classifier is scored again without retraining.

| Error | Imitates | Severity range | Macro AUROC, mild | Macro AUROC, severe |
|---|---|---|---|---|
| Lead misalignment | leads placed out of step with each other | shifts up to 0.02-0.5 s | 0.871 | 0.598 |
| Low-pass filtering | a low-resolution scan or thick trace | cutoff 20 to 5 Hz | 0.926 | 0.646 |
| Printout layout | only what a 3x4 printout shows, the rest set to 0 | one level | | 0.768 |
| Amplitude scaling | a misread voltage calibration | gain 0.9 to 0.5 | 0.932 | 0.860 |
| Missing segments | part of a trace lost under a crease or stain | 10% to 75% of each lead | 0.932 | 0.857 |
| Baseline wander | a baseline traced from a tilted or creased scan | 0.05 to 1 mV drift | 0.934 | 0.889 |
| White noise | small, independent tracing errors | SNR 30 to 0 dB | 0.935 | 0.908 |

![Macro AUROC under each simulated error](docs/figures/simulated_errors_auroc_by_family.png)

- **Equal SNR does not mean equal harm.** At about 6 dB SNR, losing a quarter of each lead costs
  0.011 macro AUROC, halving the voltage costs 0.074 and a 10 Hz low-pass filter costs 0.172.
- **Timing between leads matters most.** Random shifts of at most 0.02 s already cost 0.064.
- **Detail up to about 20 Hz is essential.** A 20 Hz low-pass filter costs 0.009; 10 Hz costs 0.172.
- **Shrinking voltages mainly breaks hypertrophy detection**, which relies on absolute amplitude:
  at gain 0.5, HYP AUROC falls from 0.910 to 0.694 while other classes lose at most 0.053.
- **Thresholds suffer more than ranking.** At 0 dB white noise, macro F1 falls from 0.758 to 0.638
  while macro AUROC falls only 0.027.

![Change in macro AUROC against SNR](docs/figures/simulated_errors_auroc_change_vs_snr.png)

### 3. Printout-aware training

Simulated printouts cost the baseline classifier 0.17 AUROC. To see whether that is lost information
or an unprepared model, two models were retrained after removing all 968 patients who appear in the
Kaggle images: a **standard model** (the baseline recipe) and a **layout-aware model** that only
ever sees the printed 2.5 s of each lead. Record matching found the PTB-XL source of 885 of the 977
Kaggle ECGs (correlation of at least 0.95, median 0.990); 865 of them have a diagnosis and form the
*competition set*.

| Model and input | PTB-XL test split (2,006 ECGs) | Competition set (865 ECGs) |
|---|---|---|
| Standard model, full 10 s signal | 0.935 (0.928-0.942) | 0.941 (0.932-0.950) |
| Standard model, printout with the rest set to 0 | 0.755 (0.740-0.770) | 0.773 (0.752-0.794) |
| Standard model, the printed 2.5 s per lead | 0.701 (0.687-0.715) | 0.724 (0.704-0.744) |
| **Layout-aware model, the printed 2.5 s per lead** | **0.925 (0.917-0.932)** | **0.928 (0.917-0.939)** |

The layout-aware model is only 0.010 below the full-signal model on the test split (paired 95% CI
-0.013 to -0.007) and 0.170 above the standard model reading the same printout. **The printout keeps
enough information; the standard model simply was not trained for it.** Its 0.928 on the
competition set is the score a perfect digitizer would allow.

### 4. Real-image evaluation

[ECG-Digitiser](https://github.com/felixkrones/ECG-Digitiser), the winning method of the PhysioNet
Challenge 2024, traced all 9 image types of the 865 ECGs: 7,785 images in 8.6 hours on two T4 GPUs,
with no failures. Each traced signal is scored against the true one, and the classifiers are then
scored on it. Every change below is paired: the same models, on the same ECGs, against their true
PTB-XL signals.

The competition identifies image types only by a code. Type 0001 is a clean computer-rendered page;
here the others are grouped by image size into *scan-sized* (about 2130 x 1652 px) and
*photo-sized* (4032 x 3024 or 3000 x 4000 px, typical of phone cameras).

**Layout-aware model** (score on the true signal: 0.928)

| Image type | Size | Median SNR (dB) | Rescaled by digitizer | AUROC, as traced | AUROC, baseline-corrected | Change from true signal (95% CI) |
|---|---|---|---|---|---|---|
| 0001 | clean render | 12.9 | 0.2% | 0.925 | **0.928** | 0.000 (-0.006 to +0.006) |
| 0003 | scan-sized | 3.4 | 0.6% | 0.912 | 0.922 | -0.006 (-0.012 to 0.000) |
| 0004 | scan-sized | 3.2 | 1.0% | 0.908 | 0.916 | -0.012 (-0.019 to -0.006) |
| 0011 | scan-sized | -0.5 | 3.2% | 0.888 | 0.907 | -0.021 (-0.028 to -0.013) |
| 0012 | scan-sized | -1.4 | 7.4% | 0.862 | 0.886 | -0.042 (-0.052 to -0.033) |
| 0010 | photo-sized | -6.2 | 23% | 0.761 | 0.846 | -0.082 (-0.095 to -0.068) |
| 0005 | photo-sized | -11.8 | 55% | 0.586 | 0.687 | -0.241 (-0.265 to -0.217) |
| 0009 | photo-sized | -10.6 | 61% | 0.556 | 0.640 | -0.288 (-0.311 to -0.264) |
| 0006 | photo-sized | -13.3 | 59% | 0.527 | 0.575 | -0.353 (-0.379 to -0.327) |
| **All images** | | -2.3 | 23% | 0.790 | **0.830** | -0.098 (-0.105 to -0.091) |

SNR is measured on the traces as the digitizer returned them. *Rescaled* is the share of images
the digitizer squeezed into ±1 mV because a traced value exceeded 10 mV.

- **Clean images lose nothing.** On type 0001 the change is 0.000, with an interval that includes
  zero. When the digitizer works, the classifier cannot tell the difference.
- **The digitizer's rescaling rule causes much of the loss.** Across all types, the 1,825 images it
  rescaled score 0.532 (baseline-corrected), against 0.882 for the other 5,960.
  Rescaling throws away the voltage calibration, which the classifier depends on.
- **Many traces sit at the wrong height.** Removing each lead's constant offset raises the SNR of
  the median image from -2.3 to 5.7 dB, and baseline correction raises accuracy from 0.790 to
  0.830.
- **The standard model is far less robust.** Reading the traced signal on its 10 s grid, it loses
  0.038 even on clean images, and 0.159 across all images after baseline correction (0.614
  against its own 0.773 on true printouts).
- **SNR again falls short as a guide.** Photos traced at -10 to -13 dB lose 0.34-0.40 macro
  AUROC, while simulated baseline wander at a similar SNR cost only 0.046: real errors combine
  rescaling, drift and tracing mistakes, and the combination is far more harmful.

![Change in macro AUROC against SNR, real and simulated errors](docs/figures/real_images_auroc_change_vs_snr.png)

## Reproducing the results

Requires Python 3.11 or newer. PTB-XL is downloaded automatically on first use.

```bash
git clone https://github.com/Ishaanv1905/ECG_DIGITIZATION_CLASSIFICATION.git
cd ECG_DIGITIZATION_CLASSIFICATION
pip install -e ".[dev]"
```

A quick check of the pipeline on a small sample runs on a CPU in a few minutes. Its scores are not
meaningful:

```bash
python -m ecg_fidelity.train_classifier --limit 200 --epochs 2 --batch-size 64 --out results/smoke
```

Each part writes to its own folder in `results/`:

| Step | Command or notebook | Output folder | Time |
|---|---|---|---|
| 1. Baseline classifier | `python -m ecg_fidelity.train_classifier` or [notebook 01](notebooks/01_train_classifier_kaggle.ipynb) | `baseline_classifier/` | 17 min on a T4 |
| 2. Simulated errors | `python -m ecg_fidelity.robustness` | `simulated_errors/` | 43 min, CPU |
| 3a. Record matching | [notebook 02](notebooks/02_match_competition_kaggle.ipynb) | `record_matching/` | 7 min, CPU |
| 3b. Printout-aware training | [notebook 03](notebooks/03_train_printout_models_kaggle.ipynb) | `printout_models/` | 21 min on a T4 |
| 4a. Digitization | [notebook 04](notebooks/04_digitize_competition_kaggle.ipynb) | `digitized_images/` | 8.6 h on 2 T4s |
| 4b. Real-image evaluation | `python -m ecg_fidelity.score_digitized` | `digitized_scores/` | 16 min, CPU |

Steps 3a to 4a need the competition data, so they run as Kaggle notebooks with that data attached.
Each notebook contains all the code it needs: import it into Kaggle, attach the data and run it,
then download its output zip into `results/`. Every command has `--help` for its options.

## Project structure

```text
src/ecg_fidelity/
  ptbxl.py                  PTB-XL download, labels, splits and signal reading
  model.py                  1D residual network
  training.py               training loop, printout-style augmentation, windowed inference
  metrics.py                AUROC, AUPRC, F1 and patient-level bootstrap intervals
  baselines.py              prevalence and logistic-regression baselines
  perturbations.py          simulated digitization errors, printout layout and SNR
  competition.py            reading the Kaggle data and matching it to PTB-XL
  digitization.py           placing traced leads on the time grid, baseline correction, SNR
  train_classifier.py       part 1: baseline classifier
  robustness.py             part 2: simulated digitization errors
  match_competition.py      part 3: record matching
  train_printout_models.py  part 3: standard and layout-aware models
  digitize_competition.py   part 4: running ECG-Digitiser on the images
  score_digitized.py        part 4: scoring the classifiers on traced signals
scripts/build_kaggle_notebook.py   packs the package into the Kaggle notebooks
notebooks/                  generated, self-contained Kaggle notebooks
docs/figures/               figures shown in this README
tests/                      unit and end-to-end tests on synthetic data
```

## Development

```bash
pytest                                    # 64 tests, no dataset needed
ruff check . && ruff format .
python scripts/build_kaggle_notebook.py   # after changing anything in src/
```

GitHub Actions runs the linter and the tests on every push.

## Limitations

- This is a research project, not a medical device. It must not be used for diagnosis.
- PTB-XL comes from a single source, so results may not carry over to other hospitals or devices.
- One digitizer was tested. Its rescaling rule and its rotation step (which found no grid lines on
  most non-clean images) shape the real-image results.
- The diagnoses of the Kaggle images come from matching them to PTB-XL by signal correlation; 865
  of 977 ECGs could be matched confidently and labelled.
- Only the five diagnostic superclasses are evaluated, not individual conditions.

## Future work

- Re-digitize the rescaled images while keeping their original voltages, to measure how much of the
  loss on photos the rescaling rule alone explains.
- Compare several digitizers on the same images to see whether the ranking by SNR matches the
  ranking by diagnostic accuracy.
- Predict from the image or the traced signal whether a digitized ECG is reliable enough to
  classify, and flag the ones that are not.
- Train the classifier with simulated digitization errors as augmentation.

## License and acknowledgements

Code is released under the [MIT License](LICENSE).

- **PTB-XL** by Wagner et al., published on PhysioNet under CC BY 4.0. It is downloaded, not
  included here.
- **Evaluation setup** follows Strodthoff et al.,
  ["Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL"](https://arxiv.org/abs/2004.13701).
- **ECG images** from the Kaggle competition
  [PhysioNet - Digitization of ECG Images](https://www.kaggle.com/competitions/physionet-ecg-image-digitization)
  (CC BY 4.0). Its rules do not allow redistributing the data, so no images, signals or per-record
  results are included here; the notebooks read the data inside Kaggle.
- **[ECG-Digitiser](https://github.com/felixkrones/ECG-Digitiser)** by Krones et al. (BSD 2-Clause),
  installed by the notebook at a fixed commit.
