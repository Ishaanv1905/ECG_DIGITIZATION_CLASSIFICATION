# ECG Digitization Robustness

[![CI](https://github.com/Ishaanv1905/ecg-digitization-robustness/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishaanv1905/ecg-digitization-robustness/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

A study of how much diagnostic accuracy a deep-learning ECG classifier loses when its input is not
a recorded signal but a signal *digitized* from an image of a paper ECG. It combines a controlled
robustness analysis on the PTB-XL dataset with an end-to-end evaluation on 7,785 images of ECG
printouts, from clean renders to scans and phone photos, digitized by the winning method of the
PhysioNet Challenge 2024.

## Contents

1. [The problem](#the-problem)
2. [Research questions](#research-questions)
3. [Data](#data)
4. [Method](#method)
5. [Results](#results)
6. [Key takeaways](#key-takeaways)
7. [Limitations](#limitations)
8. [Reproducing the results](#reproducing-the-results)
9. [Project structure](#project-structure)
10. [Future work](#future-work)
11. [License and acknowledgements](#license-and-acknowledgements)

## The problem

An **electrocardiogram (ECG)** records the electrical activity of the heart. The standard clinical
ECG is a **12-lead** recording: twelve voltage-over-time signals, each viewing the heart from a
different angle, usually 10 seconds long. Deep-learning classifiers trained on such signals can
detect conditions like myocardial infarction (heart attack) or conduction disorders with high
accuracy.

Those classifiers need the digital signal. Yet a large share of the world's ECGs, in hospital
archives and in clinics with older machines, exist only as **paper printouts** or images of them.
Recovering the signal from an image is called **ECG digitization**: a digitizer locates the grid
and the traces in the image and converts each trace back into millivolts over time.

Digitization is imperfect, and it starts from incomplete information. The standard **3x4 printout
layout** arranges the twelve leads in three rows and four columns of 2.5 seconds each, so every
lead is shown for only 2.5 of its 10 seconds. A 13th strip along the bottom, the **rhythm strip**,
repeats lead II in full.

Digitizers are usually benchmarked by the **signal-to-noise ratio (SNR)** between the recovered and
the true signal. SNR measures how *similar* the signals look, not whether a classifier reading the
recovered signal still reaches the right diagnosis. A small error in a diagnostically important
place can matter more than a large error elsewhere. This project measures the diagnostic cost of
digitization directly.

## Research questions

1. **Sensitivity:** which kinds of digitization error degrade diagnostic accuracy most, and does
   SNR predict that degradation?
2. **Printout format:** can a classifier diagnose from only what a 3x4 printout shows?
3. **Real images:** how much accuracy survives a state-of-the-art digitizer on real scans and phone
   photos, and what drives the loss?

## Data

**[PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)** is the main dataset: 21,388
clinical 12-lead ECGs of 10 s with cardiologist-annotated diagnoses, used at 100 Hz. Each ECG is
labelled with one or more of five **diagnostic superclasses**: normal (NORM), myocardial infarction
(MI), ST/T change (STTC), conduction disturbance (CD) and hypertrophy (HYP). This makes the task
**multi-label classification**. The dataset's recommended folds give a patient-disjoint split:
folds 1-8 for training, 9 for validation and 10 for testing.

**Real ECG images** come from the Kaggle competition
[PhysioNet - Digitization of ECG Images](https://www.kaggle.com/competitions/physionet-ecg-image-digitization)
(October 2025 to January 2026), whose goal was to reconstruct ECG signals from images. Its training
set contains 977 ECGs. Each comes with its true signal and nine images of the same 3x4 printout: one
clean computer render and eight versions degraded in different ways, from colour and black-and-white
scans to mouldy paper, stains, physical damage and mobile-phone photos. Scoring a classifier on
each kind of image separately shows which kinds of degradation it can tolerate.

The competition provides signals and images but no diagnoses. Its ECGs, however, come from PTB-XL,
so **record matching** recovers the diagnosis: each competition signal is correlated with PTB-XL
recordings, and confident matches (correlation of at least 0.95) inherit the PTB-XL labels and
patient ID. 885 of the 977 ECGs match confidently (median correlation 0.990, against a median of
0.41 for the second-best record), and 865 of those have a diagnosis. These 865 ECGs, 7,785 images
in total, are called the **competition set** below; the competition's training data serves here as
a benchmark for digitization.

## Method

The study has four parts. Each is a command-line module in `src/ecg_fidelity/`.

```mermaid
flowchart LR
    P[(PTB-XL signals)] --> B[1. Baseline<br/>classifier]
    B --> S[2. Simulated<br/>digitization errors]
    K[(Kaggle ECG images)] --> M[Record matching]
    P --> M
    M --> T[3. Printout-aware<br/>training]
    K --> D[Digitization with<br/>ECG-Digitiser]
    M --> D
    T --> E[4. Real-image<br/>evaluation]
    D --> E
```

### 1. Baseline classifier

A **1D residual network (ResNet)** with six residual blocks (64, 128 and 256 channels, kernel size
7), global average and max pooling, and a linear output layer with one sigmoid per class. Inputs
are scaled by one global mean and standard deviation rather than per ECG, because absolute voltage
carries diagnostic information (hypertrophy is diagnosed largely from amplitude). The network is
trained for 30 epochs on random 2.5 s windows with AdamW and a one-cycle learning-rate schedule;
at test time, predictions are averaged over half-overlapping 2.5 s windows. Three random seeds
are trained and averaged into an **ensemble**. A prevalence baseline and logistic regression on
handcrafted features serve as reference points.

### 2. Simulated digitization errors

The clean test ECGs are distorted by seven error families that imitate specific digitizer failures,
each at several severities, and the trained classifier is scored again **without retraining**:
white noise, baseline wander, amplitude scaling, lead misalignment, low-pass filtering, missing
segments, and the printout layout itself (everything outside the printed 2.5 s blanked to zero).
For each condition the SNR of the distorted signals is recorded, which places every error on the
axis digitizers are ranked by.

### 3. Printout-aware training

Two models are retrained after removing every patient who appears in the competition set from
training, validation and test data (968 patients), so the competition ECGs are unseen:

- a **standard model**, trained on full 10 s signals with the baseline recipe;
- a **layout-aware model**, trained only on the **printed view**: the 2.5 s of each lead that a
  3x4 printout shows, stacked into a 12 x 2.5 s input. As augmentation, the window of each printout
  column is shifted randomly by up to 1.25 s, with leads of the same column sharing a window as on
  paper.

### 4. Real-image evaluation

Every image of the competition set is digitized with
[ECG-Digitiser](https://github.com/felixkrones/ECG-Digitiser) (Krones et al., winner of the
PhysioNet Challenge 2024): Hough-transform rotation correction, nnU-Net segmentation of the twelve
lead traces, and vectorisation of each trace into millivolts at 500 Hz. The traces are resampled to
100 Hz and placed at their printed positions on the 10 s time grid. Both models then classify
them, in two variants:

- **as traced**, exactly as the digitizer returned them;
- **baseline-corrected**, with each lead's median voltage subtracted, which removes the constant
  vertical offset a digitizer introduces when it places a trace at the wrong height.

Every score is **paired** with the same model's score on the true PTB-XL signals of the same ECGs,
which is what a perfect digitizer would achieve. The difference is the diagnostic cost of
digitization alone.

### Evaluation protocol

- **Metric:** **macro AUROC**, the area under the ROC curve averaged over the five classes. It is
  threshold-free and weights rare classes equally; 1.0 is perfect, 0.5 is chance. Macro AUPRC and
  macro F1 (thresholds chosen on validation data) are also reported.
- **Uncertainty:** 95% confidence intervals from a **patient-level bootstrap** (1,000 resamples).
  Patients rather than ECGs are resampled, because ECGs of one patient are correlated.
- **Comparisons:** changes in AUROC use a **paired bootstrap**: both conditions are scored on the
  same resampled patients, which cancels sampling noise common to both.

## Results

| Setting | Model | Macro AUROC |
|---|---|---|
| Clean 10 s signals (PTB-XL test) | Standard | 0.935 |
| Clean printout layout, rest blanked (PTB-XL test) | Standard | 0.755 |
| Clean printed view (PTB-XL test) | Layout-aware | 0.925 |
| Digitized clean render (competition set) | Layout-aware, baseline-corrected | 0.928 |
| Digitized, all 7,785 images (competition set) | Layout-aware, baseline-corrected | 0.830 |
| Digitized phone photo of a laptop screen (competition set) | Layout-aware, baseline-corrected | 0.575 |

### 1. Baseline classifier

On the PTB-XL test fold (2,158 ECGs):

| Model | Macro AUROC (95% CI) | Macro AUPRC | Macro F1 |
|---|---|---|---|
| Prevalence (no skill) | 0.500 | 0.259 | 0.401 |
| Logistic regression on handcrafted features | 0.864 (0.853-0.874) | 0.698 | 0.663 |
| ResNet, single seed (mean of 3) | 0.930 (seed std 0.0004) | 0.830 | 0.754 |
| **ResNet, 3-seed ensemble** | **0.935 (0.927-0.941)** | 0.839 | 0.758 |

Per-class AUROC: NORM 0.954, MI 0.938, STTC 0.941, CD 0.930, HYP 0.910. This is in line with the
0.930 reported by [Strodthoff et al.](https://arxiv.org/abs/2004.13701) for a comparable 1D ResNet
on the same task and splits.

### 2. Simulated digitization errors

Macro AUROC of the baseline ensemble (0.935 on clean signals) at the mildest and most severe level
of each error:

| Error | Imitates | Mild | Severe |
|---|---|---|---|
| Lead misalignment | leads placed out of step with each other | 0.871 (shifts up to 0.02 s) | 0.598 (up to 0.5 s) |
| Low-pass filtering | a low-resolution scan or thick trace | 0.926 (20 Hz cutoff) | 0.646 (5 Hz) |
| Printout layout | only the printed 2.5 s per lead, rest set to 0 | | 0.768 |
| Amplitude scaling | a misread voltage calibration | 0.932 (gain 0.9) | 0.860 (gain 0.5) |
| Missing segments | trace lost under a crease or stain | 0.932 (10% of each lead) | 0.857 (75%) |
| Baseline wander | baseline traced from a tilted or creased scan | 0.934 (0.05 mV) | 0.889 (1 mV) |
| White noise | small, independent tracing errors | 0.935 (30 dB SNR) | 0.908 (0 dB) |

The figure below shows every severity level. Each panel is one error family; points are the
ensemble's macro AUROC with a 95% interval on its change from clean signals (dashed line), and grey
lines are the individual seeds.

![Macro AUROC under each simulated error](docs/figures/simulated_errors_auroc_by_family.png)

The next figure places all conditions on the SNR axis. Each point is one error at one severity;
the horizontal position is the SNR of the distorted signals and the vertical position is the
change in macro AUROC. If SNR predicted diagnostic harm, the points would form a single curve.
They do not:

![Change in macro AUROC against SNR, simulated errors](docs/figures/simulated_errors_auroc_change_vs_snr.png)

- **Equal SNR, unequal harm.** At about 6 dB, losing a quarter of each lead costs 0.011 macro
  AUROC, halving the voltage costs 0.074, and a 10 Hz low-pass filter costs 0.172.
- **Inter-lead timing matters most.** Random shifts of at most 0.02 s already cost 0.064.
- **Frequency content up to about 20 Hz is essential.** A 20 Hz cutoff costs 0.009; 10 Hz costs
  0.172.
- **Amplitude errors mainly hurt hypertrophy detection**, which relies on absolute voltage: at gain
  0.5, HYP AUROC falls from 0.910 to 0.694 while the other classes lose at most 0.053.
- **Calibration suffers before ranking.** At 0 dB white noise, macro F1 falls from 0.758 to 0.638
  while macro AUROC falls only 0.027.

### 3. Printout-aware training

| Model and input | PTB-XL test (2,006 ECGs) | Competition set (865 ECGs, true signals) |
|---|---|---|
| Standard, full 10 s signal | 0.935 (0.928-0.942) | 0.941 (0.932-0.950) |
| Standard, printout layout with the rest set to 0 | 0.755 (0.740-0.770) | 0.773 (0.752-0.794) |
| Standard, printed view | 0.701 (0.687-0.715) | 0.724 (0.704-0.744) |
| **Layout-aware, printed view** | **0.925 (0.917-0.932)** | **0.928 (0.917-0.939)** |

The layout-aware model is only 0.010 below the full-signal model on the test fold (paired 95% CI
-0.013 to -0.007), and 0.170 above the standard model reading the same printout. The large printout
loss in part 2 therefore came from **distribution shift**, a model never trained on that input
format, not from missing information. The layout-aware model's 0.928 on the competition set is the
ceiling for the real-image evaluation: the score of a perfect digitizer.

### 4. Real-image evaluation

ECG-Digitiser traced all 7,785 images without a failure (8.6 hours on two NVIDIA T4 GPUs).
Results of the layout-aware model by image type, against its 0.928 on the true signals:

| Image type | Median trace SNR (dB) | AUROC as traced | AUROC baseline-corrected | Change from true signal (95% CI) |
|---|---|---|---|---|
| Clean render | 12.9 | 0.925 | **0.928** | 0.000 (-0.006 to +0.006) |
| Colour scan | 3.4 | 0.912 | 0.922 | -0.006 (-0.012 to 0.000) |
| Black-and-white scan | 3.2 | 0.908 | 0.916 | -0.012 (-0.019 to -0.006) |
| Mouldy print, colour scan | -0.5 | 0.888 | 0.907 | -0.021 (-0.028 to -0.013) |
| Mouldy print, black-and-white scan | -1.4 | 0.862 | 0.886 | -0.042 (-0.052 to -0.033) |
| Phone photo, heavily damaged print | -6.2 | 0.761 | 0.846 | -0.082 (-0.095 to -0.068) |
| Phone photo of a print | -11.8 | 0.586 | 0.687 | -0.241 (-0.265 to -0.217) |
| Phone photo, stained and soaked print | -10.6 | 0.556 | 0.640 | -0.288 (-0.311 to -0.264) |
| Phone photo of a laptop screen | -13.3 | 0.527 | 0.575 | -0.353 (-0.379 to -0.327) |
| **All images** | -2.3 | 0.790 | **0.830** | -0.098 (-0.105 to -0.091) |

The figure below shows the same comparison for both models. Each column is one image type; the
black bar is the model's score on the true signals (the perfect-digitizer ceiling), blue is the
score on the traces as returned, and orange is the score after baseline correction.

![Macro AUROC on digitized ECGs, by image type](docs/figures/real_images_auroc_by_type.png)

- **Scans are digitized almost losslessly for diagnosis.** The clean render loses nothing, and
  colour and black-and-white scans lose at most 0.012 after baseline correction.
- **Phone photos are where the pipeline fails.** Three of the four photo types fall to 0.58-0.69,
  close to chance (0.5).
- **One post-processing rule explains much of the loss.** When any traced value exceeds 10 mV,
  ECG-Digitiser linearly rescales the whole ECG into ±1 mV, which destroys the voltage calibration.
  This affected 1,825 images, almost all of them photos. Those images score 0.532
  (baseline-corrected); the other 5,960 score 0.882.
- **Baseline correction is a cheap, consistent gain.** Subtracting each lead's median raises
  accuracy on every image type, by 0.040 overall.
- **The standard model is far less robust.** On the same traces it loses 0.038 even on the clean
  render and reaches 0.614 overall (baseline-corrected), against 0.773 on true printouts.

The final figure places each image type on the SNR axis of part 2, with the simulated errors in
grey:

![Change in macro AUROC against SNR, real and simulated errors](docs/figures/real_images_auroc_change_vs_snr.png)

Real errors broadly follow the simulated trend, but SNR remains a weak guide: phone photos traced
at -10 to -13 dB lose 0.34-0.40 macro AUROC, while simulated baseline wander at a similar SNR cost
only 0.046. Real digitization errors are compound (rescaling, drift and tracing errors at once),
and the combination is far more harmful than any single error of the same SNR.

## Key takeaways

- A classifier can diagnose reliably from a paper ECG, **provided it is trained on the printout
  format**: the layout-aware model loses only 0.010 macro AUROC against the full recording.
- With a good digitizer and a scanned page, **digitization costs almost no diagnostic accuracy**.
- **Phone photos remain the weak point**, and a large part of the loss comes from one fixable
  post-processing step of the digitizer rather than from the classifier.
- **SNR is an unreliable proxy for diagnostic quality**, for simulated and real errors alike.
  Digitizers should also be evaluated by the accuracy of a downstream classifier.

## Limitations

- This is a research project, not a medical device, and must not be used for diagnosis.
- PTB-XL comes from a single source, so results may not transfer to other hospitals or devices.
- One digitizer was evaluated. Its rescaling rule and its rotation step, which found no grid lines
  on most degraded images, shape the real-image results; a stronger digitizer may do much better
  on photos.
- Diagnoses for the competition images come from correlation-based record matching; 865 of 977
  ECGs could be matched confidently and labelled.
- Only the five diagnostic superclasses are evaluated, not individual conditions.

## Reproducing the results

Requires Python 3.11 or newer. PTB-XL is downloaded automatically on first use.

```bash
git clone https://github.com/Ishaanv1905/ecg-digitization-robustness.git
cd ecg-digitization-robustness
pip install -e ".[dev]"
```

A quick check of the pipeline on a small sample runs on a CPU in a few minutes (its scores are not
meaningful):

```bash
python -m ecg_fidelity.train_classifier --limit 200 --epochs 2 --batch-size 64 --out results/smoke
```

Each step writes to its own folder in `results/`:

| Step | Command or notebook | Output folder | Run time |
|---|---|---|---|
| 1. Baseline classifier | `python -m ecg_fidelity.train_classifier` or [notebook 01](notebooks/01_train_classifier_kaggle.ipynb) | `baseline_classifier/` | 17 min on a T4 GPU |
| 2. Simulated errors | `python -m ecg_fidelity.robustness` | `simulated_errors/` | 43 min on a CPU |
| 3a. Record matching | [notebook 02](notebooks/02_match_competition_kaggle.ipynb) | `record_matching/` | 7 min on a CPU |
| 3b. Printout-aware training | [notebook 03](notebooks/03_train_printout_models_kaggle.ipynb) | `printout_models/` | 21 min on a T4 GPU |
| 4a. Digitization | [notebook 04](notebooks/04_digitize_competition_kaggle.ipynb) | `digitized_images/` | 8.6 h on two T4 GPUs |
| 4b. Real-image evaluation | `python -m ecg_fidelity.score_digitized` | `digitized_scores/` | 16 min on a CPU |

Steps 3a to 4a need the competition data, which may not be redistributed, so they run as Kaggle
notebooks with the data attached. Each notebook is self-contained: import it into Kaggle, attach
the competition data, run it and download its output zip into `results/`. Every command lists its
options with `--help`.

## Project structure

```text
src/ecg_fidelity/
  ptbxl.py                  PTB-XL download, labels, splits and signal reading
  model.py                  1D residual network
  training.py               training loop, printed-view augmentation, windowed inference
  metrics.py                AUROC, AUPRC, F1 and patient-level bootstrap intervals
  baselines.py              prevalence and logistic-regression baselines
  perturbations.py          simulated digitization errors, printout layout and SNR
  competition.py            reading the competition data and matching it to PTB-XL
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

Development:

```bash
pytest                                    # 64 tests, no dataset needed
ruff check . && ruff format .
python scripts/build_kaggle_notebook.py   # after changing anything in src/
```

GitHub Actions runs the linter and the tests on every push.

## Future work

- Re-digitize the rescaled images while keeping their original voltages, to measure how much of
  the loss on photos the rescaling rule alone explains.
- Evaluate further digitizers on the same images, to test whether ranking digitizers by SNR agrees
  with ranking them by diagnostic accuracy.
- Predict from the image or the traced signal whether a digitized ECG is reliable enough to
  classify, and flag those that are not.
- Train the classifier with simulated digitization errors as augmentation.

## License and acknowledgements

Code is released under the [MIT License](LICENSE).

- **PTB-XL** by Wagner et al., published on PhysioNet under CC BY 4.0; downloaded, not included.
- **Evaluation setup** follows Strodthoff et al.,
  ["Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL"](https://arxiv.org/abs/2004.13701).
- **ECG images** from the Kaggle competition
  [PhysioNet - Digitization of ECG Images](https://www.kaggle.com/competitions/physionet-ecg-image-digitization)
  (CC BY 4.0). Its rules do not allow redistributing the data, so no images, signals or per-record
  results are included here.
- **[ECG-Digitiser](https://github.com/felixkrones/ECG-Digitiser)** by Krones et al. (BSD 2-Clause),
  installed by the digitization notebook at a fixed commit.
