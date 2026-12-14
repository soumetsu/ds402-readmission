"""Fit the adjusted primary diagnosis analysis on development patients."""

import csv
import math
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from statsmodels.discrete.discrete_model import Logit

from summarize_cohort import development_encounters
from summarize_diagnoses import DATA, MANIFEST, diagnosis_group


NUMERIC_COVARIATES = ("number_inpatient", "time_in_hospital", "num_procedures")
DIAGNOSIS_REFERENCE = "Diabetes"
AGE_REFERENCE = "[60-70)"
OUTPUT_DIR = Path("report_outputs")
ALPHA = 0.05


def analysis_data():
    records = []
    excluded = Counter()
    for row in development_encounters(DATA, MANIFEST):
        group = diagnosis_group(row["diag_1"])
        if group == "Unknown":
            excluded["missing_primary_diagnosis"] += 1
            continue
        if any(row[field].strip() in {"", "?"} for field in ("age", *NUMERIC_COVARIATES)):
            excluded["missing_adjustment_variable"] += 1
            continue
        records.append({
            "early_readmission": int(row["readmitted"] == "<30"),
            "diagnosis_group": group,
            "age": row["age"],
            **{field: int(row[field]) for field in NUMERIC_COVARIATES},
        })
    return pd.DataFrame(records), excluded


def indicators(values, reference, prefix):
    encoded = pd.get_dummies(values, prefix=prefix, dtype=float)
    return encoded.drop(columns=f"{prefix}_{reference}")


def fit_model(outcome, predictors):
    if np.linalg.matrix_rank(predictors.to_numpy()) != predictors.shape[1]:
        raise ValueError("The model design matrix does not have full column rank.")
    result = Logit(outcome, predictors, missing="raise").fit(disp=False, maxiter=200)
    if not result.mle_retvals["converged"] or not np.isfinite(result.bse).all():
        raise RuntimeError("The logistic model failed to produce stable estimates.")
    return result


def write_csv(filename, header, rows):
    with (OUTPUT_DIR / filename).open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    data, excluded = analysis_data()
    outcome = data["early_readmission"]
    group_counts = pd.crosstab(data["diagnosis_group"], outcome)
    if list(group_counts.columns) != [0, 1] or (group_counts == 0).any().any():
        raise ValueError("A diagnosis group has no observed positives or no observed negatives.")

    base = data.loc[:, list(NUMERIC_COVARIATES)].astype(float)
    base.insert(0, "intercept", 1.0)
    base = base.join(indicators(data["age"], AGE_REFERENCE, "age"))
    diagnosis = indicators(data["diagnosis_group"], DIAGNOSIS_REFERENCE, "diag")
    reduced = fit_model(outcome, base)
    full = fit_model(outcome, base.join(diagnosis))

    statistic = 2 * (full.llf - reduced.llf)
    degrees_of_freedom = diagnosis.shape[1]
    p_value = chi2.sf(statistic, degrees_of_freedom)
    confidence = np.exp(full.conf_int(alpha=ALPHA))

    odds_ratios = []
    for group, counts in group_counts.iterrows():
        if group == DIAGNOSIS_REFERENCE:
            odds_ratios.append((group, counts.sum(), counts[1], 1.0, "", ""))
            continue
        term = f"diag_{group}"
        low, high = confidence.loc[term]
        odds_ratios.append((
            group, counts.sum(), counts[1], math.exp(full.params[term]), low, high,
        ))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv("adjusted_diagnosis_test_development.csv", ["measure", "value"], [
        ("partition", "development"),
        ("development_patients", len(data) + excluded.total()),
        ("analysis_patients", len(data)),
        ("early_readmissions", int(outcome.sum())),
        ("excluded_missing_primary_diagnosis", excluded["missing_primary_diagnosis"]),
        ("excluded_missing_adjustment_variable", excluded["missing_adjustment_variable"]),
        ("diagnosis_reference", DIAGNOSIS_REFERENCE),
        ("age_reference", AGE_REFERENCE),
        ("reduced_log_likelihood", reduced.llf),
        ("full_log_likelihood", full.llf),
        ("likelihood_ratio_chi_square", statistic),
        ("degrees_of_freedom", degrees_of_freedom),
        ("p_value", p_value),
        ("alpha", ALPHA),
        ("python_version", platform.python_version()),
        *((package, version(package)) for package in ("statsmodels", "pandas", "numpy", "scipy")),
    ])
    write_csv("adjusted_diagnosis_odds_ratios_development.csv", [
        "diagnosis_group", "patients", "early_readmissions",
        "adjusted_odds_ratio_vs_diabetes", "ci_95_lower", "ci_95_upper",
    ], odds_ratios)
    print(f"Development patients in both models: {len(data):,}")
    print(f"Excluded for missing inputs: {excluded.total():,}")
    print(f"Likelihood-ratio test: chi-square({degrees_of_freedom}) = {statistic:.2f}, p = {p_value:.3g}")
    print(f"Saved adjusted test and odds ratio tables to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
