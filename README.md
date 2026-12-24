# CMI · Detecting body-focused repetitive behaviours from a wristband

Hair pulling, skin picking and similar body-focused repetitive behaviours (BFRBs) look a lot like everyday
gestures such as adjusting glasses or drinking. This repo tells them apart from the signals of a wrist-worn
device, using the data of the Kaggle competition
[CMI – Detect Behavior with Sensor Data](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data).

**Result: 0.839 on the competition metric**, measured on participants the models have never seen, with half
of the recordings stripped down to the IMU, exactly like the hidden test set. The original XGBoost baseline of
this repo gets 0.661 under the same protocol and scored 0.672 on the private leaderboard.

![Scores of every model with and without optical sensors](reports/figures/models.png)

| Out-of-fold score, folds split by participant | All sensors | IMU only | 50/50 mixture |
|---|---:|---:|---:|
| Original XGBoost baseline | 0.777 | 0.521 | 0.661 |
| LightGBM on new features | 0.835 | 0.764 | 0.799 |
| CNN-LSTM (2 seeds) | 0.866 | 0.799 | 0.833 |
| **Ensemble** | **0.872** | **0.805** | **0.839** |

The 95 % interval of the ensemble's mixture score is 0.827–0.850 when participants are resampled.
This is a cross-validation score: no late submission has been made with the new models yet. For orientation, 0.835
was about rank 100 and 0.820 about rank 500 of 2,657 teams on the final private leaderboard; the baseline finished
at rank 2,014.

## The task

A wristband with an IMU, five thermopiles and five 8×8 time-of-flight (ToF) sensors records one gesture at a time:
8 BFRB-like gestures and 10 ordinary ones, 8,151 recordings from 81 participants. The metric averages two scores:

- **binary F1**: is this a BFRB at all?
- **macro F1** over 9 classes: which BFRB is it, with all ordinary gestures merged into one class.

Half of the hidden test recordings contain **only the IMU**, so a model that leans on the optical sensors fails on
half of the test set.

![IMU and time-of-flight signals of a BFRB and a non-BFRB gesture](reports/figures/signals.png)

## Why the baseline looked better than it was

The first version of this repo reported 0.788 in cross-validation and then got 0.687 public / 0.672 private.
Re-running the same notebook code under stricter protocols shows where the gap comes from:

![The same baseline under three validation protocols](reports/figures/validation_gap.png)

- **Missing sensors are the main reason.** Hiding the optical sensors in half of the rows costs 0.116. Without them
  the baseline drops to 0.521: only 96 of its 8,151 training recordings looked like that.
- **Random folds** put recordings of the same person into both train and validation. That matters less than expected:
  splitting by participant costs 0.016.
- Together they bring the local score to 0.661, close to the leaderboard.
- Two bugs were found on the way: the phase features look for `behavior == "Gesture"`, a value that does not exist
  in the data (it is `"Performs gesture"`), so they are always zero; and the participant id is used as a feature.

Every other score in this README therefore comes from `StratifiedGroupKFold` by participant, scored in both sensor modes.

## What the data says

![Upside-down wearers and mirrored left-handers](reports/figures/wear.png)

- **Left-handers are mirror images.** Mirroring the IMU along x (angular velocity as a pseudo-vector), swapping
  sensors 3 and 5 and flipping the pixel grids lines them up with right-handers (map correlation 0.93–0.95).
- **Two participants wore the device rotated by 180°.** Their training recordings are corrected. Their *validation*
  recordings are left as they are, because nobody flags such people in the test set. Instead, the networks see
  10 % of the samples artificially rotated. For these two people that lifts a single network from 0.36 to 0.83 with
  all sensors and from 0.45 to 0.70 on the IMU, at a cost of 0.003–0.005 for everyone else.
- **Heading is dropped.** Absolute yaw tells where the chair was pointing, not what the hand is doing.

## Approach

1. **Signals** ([`signals.py`](src/cmi_bfrb/signals.py)): gravity from the orientation quaternion, linear
   acceleration, angular velocity, vertical/horizontal split, jerk. ToF distance becomes closeness, where "no echo"
   means "nothing nearby".
2. **LightGBM** ([`features.py`](src/cmi_bfrb/features.py), [`gbm.py`](src/cmi_bfrb/gbm.py)): 1,127 features with all
   sensors, 612 with the IMU alone: statistics of the whole recording and of its second half, time bins, spectra
   and ToF maps.
3. **CNN-LSTM** ([`nn.py`](src/cmi_bfrb/nn.py)): squeeze-and-excitation residual convolutions, a BiLSTM and attention
   pooling. Two auxiliary heads, posture and "is the gesture happening now", use labels that exist only in train.
   Augmentation: small 3D rotations, time stretching, cut-off starts, sensor dropout, mixup.
4. **Ensemble** ([`ensemble.py`](src/cmi_bfrb/ensemble.py)): separate models for each sensor mode, probabilities
   blended with weights that are cross-fitted, so no fold is scored with weights tuned on itself.

There is no early stopping on validation folds; the number of rounds and epochs is fixed.

## Where it works and where it does not

![F1 per gesture with and without optical sensors](reports/figures/per_gesture.png)

Telling BFRBs from ordinary gestures is nearly solved on this data: binary F1 is 0.993 with all sensors and
0.986 with the IMU alone. The hard part is *which* BFRB it is.

![Confusion matrices for both sensor modes](reports/figures/confusion.png)

With all sensors, 1,434 of 5,113 BFRB recordings get the wrong label, but only 49 of them are mistaken for an ordinary
gesture. The hardest pairs are eyebrow versus eyelash pulling, and pinching versus scratching the neck. Losing the
optical sensors hurts hair pulling above the ear and skin pinching the most; scratching loses little, because the
motion itself gives it away.

## Reproduce

You need [uv](https://docs.astral.sh/uv/), a Kaggle account that has joined the competition, and about 3 GB of disk.
Training uses CUDA or Apple MPS when available.

```bash
make setup
mkdir -p data/raw
for f in train.csv test.csv train_demographics.csv test_demographics.csv; do
  uvx kaggle competitions download cmi-detect-behavior-with-sensor-data -f $f -p data/raw
done
make data      # CSV -> model-ready arrays, under a minute
make train     # LightGBM + networks; under an hour on an Apple M2
make report    # reports/metrics/results.json and all figures
make baseline  # optional: re-score the original notebook
make ablation  # optional: networks without the upside-down augmentation
make test
make check     # single-sequence inference must reproduce the out-of-fold predictions
```

Training on a GPU is not bit-for-bit deterministic, so expect small differences in the third decimal.

`python -m cmi_bfrb.infer` predicts single sequences the way the evaluation API sends them.
For a late submission, `scripts/make_kaggle_dataset.sh` bundles the code and weights into a folder to upload as a
dataset, and [`kaggle/submission.py`](kaggle/submission.py) is the notebook code that serves it.

## Repository

| Path | What is inside |
|---|---|
| `src/cmi_bfrb/` | the pipeline: signals, features, models, ensemble, inference, figures |
| `scripts/` | baseline audit, inference check, Kaggle bundle |
| `tests/` | metric, geometry, augmentation and edge-case tests |
| `reports/` | metrics as JSON and the figures above |
| `eda/`, `training/`, `inference/`, `features/`, `models/` | the original notebook baseline, kept for reference |

## Limits

- **Cross-validation only.** The new models have not been scored by Kaggle. For the baseline the same protocol was
  slightly pessimistic (0.661 locally, 0.672 on the private leaderboard), but one model is not a calibration.
- **Light tuning.** Hyperparameters were set by hand and not searched. The upside-down augmentation was evaluated on the
  same folds that produce the final score, so a small optimism is possible.
- **Two upside-down wearers** are too few to say how well the augmentation generalises.
- **Lab data.** Participants performed gestures on request in four fixed postures. Everyday behaviour will be messier.

The competition data may not be redistributed, so `data/` and trained weights in `artifacts/` are not in the repo.
