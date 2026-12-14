"""Tune the readmission classifiers and choose cutoffs on development data."""

import json
import platform
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from summarize_cohort import development_encounters
from summarize_diagnoses import DATA, MANIFEST, diagnosis_group


CATEGORICAL = ["age", "diagnosis_group"]
NUMERIC = ["number_inpatient", "time_in_hospital", "num_procedures"]
OUTPUT = Path("report_outputs")
SEED = 402
FOLDS = 5


def prediction_data(encounters):
    records = [
        {
            "age": "Unknown" if row["age"].strip() in {"", "?"} else row["age"],
            "diagnosis_group": diagnosis_group(row["diag_1"]),
            **{name: row[name].strip() for name in NUMERIC},
            "early_readmission": int(row["readmitted"] == "<30"),
        }
        for row in encounters
    ]
    data = pd.DataFrame.from_records(records)
    data[NUMERIC] = data[NUMERIC].replace({"?": np.nan, "": np.nan}).astype(float)
    return data[CATEGORICAL + NUMERIC], data["early_readmission"]


def make_pipeline(model_name):
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if model_name == "logistic_regression":
        numeric_steps.append(("scale", StandardScaler()))
        model = LogisticRegression(
            class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=SEED,
        )
    elif model_name == "decision_tree":
        model = DecisionTreeClassifier(class_weight="balanced", random_state=SEED)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    preprocessing = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numeric", Pipeline(numeric_steps), NUMERIC),
    ])
    return Pipeline([("preprocess", preprocessing), ("model", model)])


def f1_cutoff(target, scores):
    precision, recall, cutoffs = precision_recall_curve(target, scores)
    precision = precision[:-1]
    recall = recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    # Thresholds are ascending. Prefer fewer flags when F1 ties.
    return float(cutoffs[np.flatnonzero(f1 == f1.max())[-1]])


def score_metrics(target, scores, cutoff):
    tn, fp, fn, tp = map(int, confusion_matrix(target, scores >= cutoff, labels=[0, 1]).ravel())
    return {
        "average_precision": float(average_precision_score(target, scores)),
        "cutoff": cutoff,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }


def main():
    features, target = prediction_data(development_encounters(DATA, MANIFEST))
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    prevalence = float(target.mean())
    comparison = [{
        "model": "constant_score",
        "mean_fold_average_precision": float(np.mean([
            target.iloc[validation].mean() for _, validation in cv.split(features, target)
        ])),
        **score_metrics(target, np.full(len(target), prevalence), prevalence),
    }]
    settings = {}
    candidates = []
    grids = {
        "logistic_regression": {"model__alpha": [10.0, 1.0, 0.1]},
        "decision_tree": {"model__max_depth": [3, 5, 8], "model__min_samples_leaf": [50, 100, 200]},
    }
    for model_name, grid in grids.items():
        print(f"Tuning {model_name} on {len(target):,} development patients...", flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            search = GridSearchCV(
                make_pipeline(model_name), grid, scoring="average_precision", cv=cv,
                error_score="raise",
            ).fit(features, target)
            scores = cross_val_predict(
                search.best_estimator_, features, target, cv=cv, method="predict_proba",
            )[:, 1]
        cutoff = f1_cutoff(target, scores)
        settings[model_name] = {"parameters": search.best_params_, "cutoff": cutoff}
        comparison.append({
            "model": model_name,
            "mean_fold_average_precision": float(search.best_score_),
            **score_metrics(target, scores, cutoff),
        })
        for index, params in enumerate(search.cv_results_["params"]):
            candidates.append({
                "model": model_name,
                "parameters": json.dumps(params, sort_keys=True),
                **{
                    f"fold_{fold + 1}_average_precision": search.cv_results_[f"split{fold}_test_score"][index]
                    for fold in range(FOLDS)
                },
                "mean_fold_average_precision": search.cv_results_["mean_test_score"][index],
                "selected": index == search.best_index_,
            })

    OUTPUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(comparison)
    table.insert(0, "partition", "development_out_of_fold")
    table.insert(1, "patients", len(target))
    table.insert(2, "early_readmissions", int(target.sum()))
    table.to_csv(OUTPUT / "model_comparison_development.csv", index=False)
    pd.DataFrame(candidates).to_csv(OUTPUT / "model_grid_development.csv", index=False)
    config = {
        "data": str(DATA),
        "manifest": str(MANIFEST),
        "partition_used_for_selection": "development",
        "patients": len(target),
        "positive_prevalence": prevalence,
        "predictors": list(features.columns),
        "folds": FOLDS,
        "seed": SEED,
        "model_selection": "maximum mean cross-validation average precision",
        "threshold_selection": "maximum pooled out-of-fold F1, highest cutoff on ties",
        "threshold_rule": "flag when score >= cutoff",
        "class_weight": "balanced",
        "models": settings,
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("scikit-learn", "pandas", "numpy", "scipy")},
    }
    (OUTPUT / "model_settings_development.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8",
    )
    print(table[["model", "average_precision", "cutoff", "precision", "recall", "f1"]].to_string(index=False))
    print(f"Saved development comparison, grid scores and selected settings to {OUTPUT}/")


if __name__ == "__main__":
    main()
