# Beyond “Seeing Is Believing”: Visual Attention and Confidence Calibration in AI-Assisted Fact Verification

**Fengyi Zhuang& Jianing Liu** · Computational Cognitive Science 3 · MSc in IT and Cognition  
University of Copenhagen · Autumn 2026

## Overview

This project is inspired by [Sun et al. (2026)](https://arxiv.org/abs/2604.01741), extending the prior research on the relationship between eye movements and decision confidence in AI-assisted factual verification. How does AI advice affect what people pay attention to, which answers they choose, and how confident they are? This project combines eye tracking with behavioral measures to study how people verify factual claims. We also test whether gaze data help predict final confidence and answer accuracy for participants the models have never seen.

## Study design

Each participant completed 12 questions adapted from [StrategyQA](https://allenai.org/data/strategyqa), with four trials in each condition. Participants first read the evidence, the question and recorded an initial answer and confidence rating. Then they reviewed the evidence with or without AI advice before giving their final answer and confidence rating.

We recorded gaze during initial reading (Stage 1) and review (Stage 2). On trials with AI advice, participants also located information they felt had influenced their decisions. This allows us to compare reported influence with attention to specific passages.

## Analysis scripts

The commands below assume that all eight Python files are in `scripts/`.

| Script | Purpose |
| --- | --- |
| `01_gaze_preprocessing.py` | Read Tobii exports, check gaze quality, and extract fixations and trial-level features. |
| `02_aoi.py` | Map fixations to areas of interest (AOIs) and calculate dwell time and revisits. |
| `03_build_dataset.py` | Extract initial response times and merge behavioral, questionnaire, and gaze data. |
| `04_model_A.py` | Fit a baseline with 11 behavioral and task features plus 5 questionnaire-based predictors. |
| `05_model_B.py` | Add 7 initial-reading gaze features to the baseline. |
| `06_model_C.py` | Add 7 review-stage gaze features to Model B and compare all three feature sets. |
| `07_supplement.py` | Test combinations of questionnaire responses, gaze features, and initial confidence. |
| `08_matched.py` | Compare four feature sets using the same classification settings for each algorithm. |

The main analyses use ridge regression for final confidence and logistic regression for answer accuracy. Nested leave-one-subject-out cross-validation keeps each test participant out of model fitting and hyperparameter selection.

## Setup

Use Python 3.10 or later. Run the following commands from the repository root in Windows PowerShell, preferably in a virtual environment.

```powershell
python -m pip install numpy pandas openpyxl scipy scikit-learn threadpoolctl
```

## Run the analysis

If you already have `master_trial.csv` and `master_participant.csv`, skip to [Modeling](#modeling).

### Prepare the data

Set `$source` to a private folder containing the participant archives (`Participant1.zip`, etc.), `Background Questionnaire_sorted.csv`, and `缺1的正确率.xlsx`. Keep the original filenames. Each archive should contain its corresponding TSV export.

```powershell
$source = "D:/CCS3/private/source"
python scripts/01_gaze_preprocessing.py "$source"
```

Step 01 creates a timestamped folder under `scripts/outputs/`. Replace the example timestamp below with the folder containing `fixations.csv` and `gaze_quality.csv`.

```powershell
$gaze = "scripts/outputs/20261221_013817_199264"
python scripts/02_aoi_v3.py "$gaze"
```

Copy `gaze_features_trial.csv` from the Step 01 folder and **one complete timestamped folder** from `$gaze/AOI_v3_outputs/` into `$source`. Preserve the `sensitivity_R02_E3/` subfolder. Step 03 searches recursively and rejects duplicate inputs. If your private archive already contains these files, pass it directly to Step 03.

```powershell
$master = "D:/CCS3/private/master"
python scripts/03_build_dataset_v2.py "$source" --out "$master"
```

Choose a new output folder for each run. Check `validation.json` and `review_flags.csv` before modeling.

### Modeling

Set `$master` to the folder containing both master CSVs. Each command runs independently and writes to a new timestamped subfolder.

```powershell
$master = "D:/CCS3/private/master"
python scripts/04_model_A_v5_2.py "$master"
python scripts/05_model_B_v7.py "$master"
python scripts/06_model_C_v2.py "$master"

# Optional classification analyses
python scripts/07_supplement_v1.py "$master"
python scripts/08_matched_v1.py "$master"
```

## Data availability

Reproducing the study requires authorized access to participant-level data. Keep raw recordings, questionnaires, master tables, and individual predictions out of the public repository. Step 01 writes to `scripts/outputs/` even when the input folder is elsewhere. Exclude that directory from version control before running the pipeline.
