# Beyond “Seeing Is Believing”: Visual Attention and Confidence Calibration in AI-Assisted Fact Verification

**Fengyi Zhuang & Jianing Liu**  
Computational Cognitive Science 3 · MSc in IT and Cognition  
University of Copenhagen · Autumn 2026

## Study

How does AI advice change a reader’s confidence when the answer stays the same? Building on [*Eyes Can't Always Tell* by Sun et al. (2026)](https://arxiv.org/abs/2604.01741), we examined how closely confidence tracked accuracy, whether readers spent longer on passages they later identified as influential, and whether gaze improved predictions for new readers.

Each of 21 participants answered 12 yes/no questions from [StrategyQA](https://allenai.org/data/strategyqa), with four trials per condition. Readers gave an initial answer and confidence rating, reviewed the evidence with no AI advice, correct AI advice or incorrect AI advice, then answered and rated their confidence again. We recorded gaze during initial reading and review. On AI trials, readers separately identified what most influenced their final answer and their confidence in it.

## Scripts

| Script | Purpose |
| --- | --- |
| [01_gaze_preprocessing.py](01_gaze_preprocessing.py) | Check Tobii recording quality and extract fixations and trial-level gaze measures. |
| [02_aoi.py](02_aoi.py) | Map fixations to areas of interest (AOIs) and compute dwell time and revisits. |
| [03_build_dataset.py](03_build_dataset.py) | Combine responses, initial response times, questionnaire data and gaze measures. |
| [04_model_A.py](04_model_A.py) | Fit the baseline using behavioural, task and questionnaire features. |
| [05_model_B.py](05_model_B.py) | Add gaze measures from initial reading. |
| [06_model_C.py](06_model_C.py) | Add review gaze and compare all three feature sets. |
| [07_supplement.py](07_supplement.py) | Compare combinations of initial confidence, gaze and questionnaire measures. |
| [08_matched.py](08_matched.py) | Compare classifiers under matched settings for high confidence and answer correctness. |
| [09_analysis.py](09_analysis.py) | Compute participant-level contrasts and model summaries, then generate Figures 2–4. |
| [10_material_figures.py](10_material_figures.py) | Draw the reading and review panels of Figure A.1 and the AOI map in Figure B.1. |
| [check_ccs3.py](check_ccs3.py) | **Optional verification.** Check labels, recompute prediction metrics and test how reconstructed responses affect Appendix D.5. |

## Data and setup

The participant data are private. Reproducing the analyses requires authorised access to the study files. Keep recordings, questionnaire responses, trial tables and predictions outside the repository. Step 01 writes to `outputs/` beside the script. Add `/outputs/` to the root `.gitignore` before running it.

Run the PowerShell commands below from the repository root in a Python 3.12 virtual environment. Replace the example paths and timestamps with your own. Use a fresh output directory for each run.

```powershell
python -m pip install numpy==2.3.5 pandas==2.2.3 openpyxl==3.1.5 scipy==1.17.0 scikit-learn==1.8.0 threadpoolctl==3.6.0 matplotlib==3.10.8 Pillow==13.0.0

$private = "D:/CCS3/private"
$source = "$private/source"
$master = "$private/master"
```

With existing master tables, start at [Model fitting](#model-fitting). With saved predictions, go directly to [Analysis and figures](#analysis-and-figures) or [Verification](#verification).

## Prepare the data

Place the participant archives (`Participant*.zip`), `Background Questionnaire_sorted.csv` and `缺1的正确率.xlsx` in `$source`. Each archive contains the corresponding Tobii TSV export.

```powershell
python ./01_gaze_preprocessing.py "$source"
$gaze = "./outputs/20261220_230000_000000"
python ./02_aoi.py "$gaze"
$aoi = "$gaze/AOI_v3_outputs/20261220_233741_789850"
```

Copy `gaze_features_trial.csv` and one complete AOI run into a fresh copy of the private input directory. Preserve the `sensitivity_R02_E3` subdirectory. Step 03 searches recursively and expects one copy of each required input.

```powershell
Copy-Item "$gaze/gaze_features_trial.csv" -Destination "$source"
Copy-Item "$aoi" -Destination "$source" -Recurse
python ./03_build_dataset.py "$source" --out "$master"
```

Inspect `validation.json` and `review_flags.csv` before fitting models.

## Model fitting

Steps 04–08 read `master_trial.csv` and `master_participant.csv` from `$master`. Each script writes to its own timestamped subdirectory. Step 06 fits all three main models independently of Steps 04 and 05. It uses nested leave-one-participant-out cross-validation, with ridge regression for final confidence and logistic regression for final answer correctness.

```powershell
python ./04_model_A.py "$master"
python ./05_model_B.py "$master"
python ./06_model_C.py "$master"
python ./07_supplement.py "$master"
python ./08_matched.py "$master"
```

## Analysis and figures

Step 09 needs `master_trial.csv`, `master_segment.csv` and one `model_C_v2_*/predictions_confidence.csv` under `$master`. It writes 17 CSV tables and three PDF figures.

```powershell
python ./09_analysis.py "$master" "$private/analysis"
```

Step 10 runs independently from the Step 02 files. Set `$aoi` to the directory containing both inputs. The two attribution screenshots in Figure A.1 are included separately in the LaTeX source.

```powershell
python ./10_material_figures.py "$aoi/aoi_check.html" "$aoi/aoi_bounds.csv" "$private/materials"
```

## Verification

The optional check reads `master_trial.csv` and saved predictions without refitting. Keep one run each of Steps 06, 07 and 08 under `$master` (`model_C_v2_*`, `supplement_v1_*` and `matched_v1_*`). It writes an aggregate report and separate CSVs for confidence regression, high-confidence classification and answer correctness.

```powershell
python ./check_ccs3.py "$master" --out "$private/verification"
```

If only the trial table and Step 06 confidence predictions are available, run the reduced check instead.

```powershell
python ./check_ccs3.py "$master" --base-only --out "$private/verification_basic"
```

Both modes check the original sample sizes and labels. For Appendix D.5, the script tests all 16 possible codings of four inferred answers and all 384 possible codings of the seven reconstructed responses.
