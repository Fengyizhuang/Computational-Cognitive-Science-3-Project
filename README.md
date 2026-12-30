# Beyond “Seeing Is Believing”

*Visual Attention and Confidence Calibration in AI-Assisted Fact Verification*

Fengyi Zhuang and Jianing Liu · University of Copenhagen

How does AI advice affect the gap between confidence and accuracy? Readers answered [StrategyQA](https://allenai.org/data/strategyqa) questions and rated their confidence before and after reviewing evidence. During review, they saw correct AI advice, incorrect advice or no advice.

Building on [*Eyes Can't Always Tell* by Sun et al. (2026)](https://arxiv.org/abs/2604.01741), we also tested whether eye movements helped predict how confident readers were and whether they answered correctly.

## Scripts

| Script | Purpose |
| --- | --- |
| [01_gaze_preprocessing.py](01_gaze_preprocessing.py) | Extract fixations and check recording quality. |
| [02_aoi.py](02_aoi.py) | Map fixations to areas of interest and measure reading time. |
| [03_build_dataset.py](03_build_dataset.py) | Combine responses, questionnaire data and gaze measures. |
| [04_model_A.py](04_model_A.py) | Fit the baseline without gaze data. |
| [05_model_B.py](05_model_B.py) | Add gaze during initial reading. |
| [06_model_C.py](06_model_C.py) | Add gaze during review and compare all three models. |
| [07_supplement.py](07_supplement.py) | Test different combinations of predictors. |
| [08_matched.py](08_matched.py) | Compare classifiers under the same settings. |
| [09_analysis.py](09_analysis.py) | Summarise the data and draw Figures 2–4. |
| [10_material_figures.py](10_material_figures.py) | Draw the study screens and the map of reading areas. |
| [verify_results.py](verify_results.py) | Check trial labels and scores from saved predictions. |

## Run the analysis

Participant data are private. Keep the data and generated files, including `outputs/`, out of Git.

Use Python 3.12 and run these PowerShell commands from the repository root. Start with a fresh `source` folder containing `Participant*.zip`, `Background Questionnaire_sorted.csv` and `trials.xlsx`. Step 03 also accepts the original workbook name.

```powershell
python -m pip install numpy==2.3.5 pandas==2.2.3 openpyxl==3.1.5 scipy==1.17.0 scikit-learn==1.8.0 threadpoolctl==3.6.0 matplotlib==3.10.8 Pillow==13.0.0

$private = "D:/study"
$source = "$private/source"
$master = "$private/master"

python ./01_gaze_preprocessing.py "$source"
```

Replace each `<run>` with the folder name printed by the preceding script.

```powershell
$gaze = "./outputs/<run>"
python ./02_aoi.py "$gaze"
$aoi = "$gaze/AOI_v3_outputs/<run>"

Copy-Item "$gaze/gaze_features_trial.csv" "$source"
Copy-Item "$aoi" "$source/aoi" -Recurse
python ./03_build_dataset.py "$source" --out "$master"
```

Check `validation.json` and `review_flags.csv` in the master folder. Step 06 fits all three models, so Steps 04 and 05 are optional. Keep one run of each model script in the folder.

```powershell
python ./06_model_C.py "$master"
python ./07_supplement.py "$master"
python ./08_matched.py "$master"
python ./09_analysis.py "$master" "$private/analysis"
python ./10_material_figures.py "$aoi/aoi_check.html" "$aoi/aoi_bounds.csv" "$private/figures"
```
## Results

A visual summary of the behavioural, eye-tracking and
predictive modelling results is presented below.

[![Study results](Results_overview.png)](Results.ipynb)

For further details, see the [Results Notebook](Results.ipynb).

To check the saved predictions from Steps 06–08, run the optional command below. Add `--base-only` if you have only the trial table and Step 06 confidence predictions.

```powershell
python ./verify_results.py "$master" --out "$private/checks"
```
