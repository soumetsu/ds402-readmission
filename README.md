# 30-day hospital readmission among patients with diabetes

For our DS 402 project, we asked whether the main reason for a hospital stay was related to a patient's odds of returning within 30 days. We used the UCI Diabetes 130-US Hospitals dataset and kept one encounter per patient. Everyone in the cohort had diabetes documented at that encounter. The recorded return could be for any reason.

We also compared class-weighted logistic regression and a decision tree. The Amazon SageMaker Clarify paper inspired us to look at who the models missed and which inputs they relied on. We did both checks locally in Python.

## Findings
The cohort included 69,973 patients, with 6,277 recorded early readmissions (8.97%). We used 55,977 patients for development and held out 13,996 for the final test. For the separate diagnosis analysis, we used the 55,968 development patients with a recorded primary diagnosis. Adding primary diagnosis group to the adjusted model improved its fit (likelihood-ratio χ²(8) = 63.86, p = 8.11 × 10⁻¹¹).

| Model | Test average precision | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.1424 | 13.1% | 44.9% | 0.2031 |
| Decision tree | 0.1315 | 11.9% | 55.8% | 0.1967 |

Both models exceeded the constant-score average precision of 0.0907. At the saved cutoffs, the tree caught 138 more early returns than logistic regression and produced 1,446 more false alarms. Both models missed a larger share of returns for patients aged 50–59 than for those aged 80–89. Shuffling prior inpatient visits lowered average precision the most for both models, followed by length of stay. The diagnosis estimates, group counts, and permutation results are in the [saved tables and figures](report_outputs/).

## Local setup
Python 3.14.10 was used. Using the terminal (best through vs code), run these commands from the repository root. 

### Linux (this is for my pc, use the windows one) 

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements-analysis.txt
mkdir -p data
```

### Windows (PowerShell)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-analysis.txt
New-Item -ItemType Directory -Force -Path data | Out-Null
```

Put these two files in `data/` before running the analysis.

- `diabetic_data.csv` from the [UCI Diabetes 130-US Hospitals dataset](https://archive.ics.uci.edu/dataset/296/diabetes%2B130-us%2Bhospitals%2Bfor%2Byears%2B1999-2008).
- `split_manifest.csv` from the team’s private file share. This file preserves the original patient assignments so you can reproduce the saved results.

## Reproduce the analysis

### Linux (Bash)

```bash
.venv/bin/python summarize_cohort.py
.venv/bin/python summarize_diagnoses.py
.venv/bin/python fit_adjusted_diagnosis.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python train_development_models.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python evaluate_reserved_test.py
.venv/bin/python audit_reserved_test_groups.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python measure_feature_importance.py
```

### Windows (PowerShell)

```powershell
.\.venv\Scripts\python.exe summarize_cohort.py
.\.venv\Scripts\python.exe summarize_diagnoses.py
.\.venv\Scripts\python.exe fit_adjusted_diagnosis.py
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe train_development_models.py
.\.venv\Scripts\python.exe evaluate_reserved_test.py
.\.venv\Scripts\python.exe audit_reserved_test_groups.py
.\.venv\Scripts\python.exe measure_feature_importance.py
```

The PowerShell thread setting applies to the current terminal session.

The training script selects the model settings and cutoffs using development patients. The test script reads those saved choices, refits on the full development partition, and scores the reserved patients. It writes the local prediction file that the group audit reads.

## Recreate report figures

### Linux (Bash)

```bash
.venv/bin/python -m pip install -c requirements-analysis.txt -r requirements-figures.txt
.venv/bin/python plot_report_figures.py
```

### Windows (PowerShell)

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements-analysis.txt -r requirements-figures.txt
.\.venv\Scripts\python.exe plot_report_figures.py
```

The included CSVs are enough to rebuild all five figures. The script writes the PNGs to `report_outputs/recreated_figures/`.

## Shared results

The shared audit drops groups with fewer than 10 total patients, so its counts can differ from the full audit totals. The plotting script uses the full audit if you have run it locally and uses the shared table otherwise. Keep the source data, split manifest, and patient-level predictions in the ignored local directories.
