# DS 402 hospital readmission analysis

This project compares class-weighted logistic regression and a decision tree for recorded 30-day inpatient readmission among patients with diabetes. It also tests for an adjusted association with primary diagnosis, compares missed readmissions across groups, and measures each classifier's reliance on the recorded predictors.

## Completed results

The cohort has 69,973 patients and 6,277 recorded early readmissions. The saved split contains 55,977 development and 13,996 reserved test patients. The adjusted analysis used 55,968 development patients with known primary diagnoses. Its likelihood-ratio test for the diagnosis terms gave χ²(8) = 63.86, p = 8.11 × 10⁻¹¹.

| Model | Reserved test average precision | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.1424 | 13.1% | 44.9% | 0.2031 |
| Decision tree | 0.1315 | 11.9% | 55.8% | 0.1967 |

The constant-score AP baseline was 0.0907. Prior inpatient visits led permutation importance for both models, followed by length of stay. The tables in [report_outputs](report_outputs/) include development results, reserved test results, diagnosis estimates, and group and feature summaries.

## Local setup

Use Python 3.14.10 with the supplied dependency versions. Run the following from the repository root in Bash.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements-analysis.txt
mkdir -p data
```

Download `diabetic_data.csv` from the [UCI Diabetes 130-US Hospitals dataset](https://archive.ics.uci.edu/dataset/296/diabetes%2B130-us%2Bhospitals%2Bfor%2Byears%2B1999-2008) into `data/`. Obtain the team's saved `split_manifest.csv` through the team's private file sharing channel and place it in the same directory. Reproducing the published partition counts and metrics requires that manifest.

## Reproduce the analysis

```bash
.venv/bin/python summarize_cohort.py
.venv/bin/python summarize_diagnoses.py
.venv/bin/python fit_adjusted_diagnosis.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python train_development_models.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python evaluate_reserved_test.py
.venv/bin/python audit_reserved_test_groups.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python measure_feature_importance.py
```

The reserved test step uses the saved development settings and cutoffs. Keep those choices fixed when reproducing the published results.

## Recreate report figures

```bash
.venv/bin/python -m pip install -c requirements-analysis.txt -r requirements-figures.txt
.venv/bin/python plot_report_figures.py
```

The figure script reads the bundled aggregate CSVs and writes copies of all five figures to `report_outputs/recreated_figures/`. You can run it using the bundled results before obtaining the original data and split manifest.

## Files shared

This repository contains analysis and plotting code, dependency versions, selected aggregate tables, saved model settings, and five figures. The shared group audit omits groups with fewer than 10 total patients. Group counts in the shared table can therefore differ from the full audit totals. The figure script reads the full local audit when available and falls back to the shared table.

The source data, original split manifest, patient-level predictions, virtual environment, console log, presentation, and Word drafts stay local to the project. These files can be handled separately through the team's agreed channels.
