"""Refit the saved classifiers on development patients and evaluate the reserved test."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import precision_recall_curve

from summarize_cohort import partitioned_encounters
from train_development_models import OUTPUT, make_pipeline, prediction_data, score_metrics


SETTINGS = OUTPUT / "model_settings_development.json"
LOCAL_RESULTS = Path("results")


def load_saved_cohort():
    config = json.loads(SETTINGS.read_text(encoding="utf-8"))
    partitions = {"development": [], "reserved_test": []}
    for partition, row in partitioned_encounters(Path(config["data"]), Path(config["manifest"])):
        partitions[partition].append(row)

    cohort = pd.read_csv(OUTPUT / "cohort_summary.csv").set_index("measure")["value"]
    for partition, rows in partitions.items():
        if len(rows) != int(cohort[f"{partition}_patients"]):
            raise ValueError(f"The {partition} size differs from the documented cohort.")
    return config, partitions


def fit_saved_models(config, development_rows):
    development_x, development_y = prediction_data(development_rows)
    if len(development_y) != config["patients"] or list(development_x.columns) != config["predictors"]:
        raise ValueError("The development data differ from the saved model settings.")

    models = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for name, settings in config["models"].items():
            model = make_pipeline(name).set_params(**settings["parameters"])
            models[name] = model.fit(development_x, development_y)
    return models


def main():
    config, partitions = load_saved_cohort()
    models = fit_saved_models(config, partitions["development"])
    test_rows = partitions["reserved_test"]
    test_x, test_y = prediction_data(test_rows)
    predictions = pd.DataFrame({
        "age": test_x["age"],
        "race": [row["race"] for row in test_rows],
        "gender": [row["gender"] for row in test_rows],
        "early_readmission": test_y,
    })
    baseline_score = config["positive_prevalence"]
    comparison = [{
        "model": "constant_score",
        **score_metrics(test_y, np.full(len(test_y), baseline_score), baseline_score),
    }]
    curves = []
    for name, model in models.items():
        scores = model.predict_proba(test_x)[:, 1]
        cutoff = config["models"][name]["cutoff"]
        comparison.append({"model": name, **score_metrics(test_y, scores, cutoff)})
        predictions[f"{name}_score"] = scores
        predictions[f"{name}_flag"] = (scores >= cutoff).astype(int)
        precision, recall, _ = precision_recall_curve(test_y, scores)
        curves.append(pd.DataFrame({"model": name, "recall": recall, "precision": precision}))

    table = pd.DataFrame(comparison)
    table.insert(0, "partition", "reserved_test")
    table.insert(1, "patients", len(test_y))
    table.insert(2, "early_readmissions", int(test_y.sum()))
    table["accuracy"] = (table["true_positive"] + table["true_negative"]) / len(test_y)
    table.to_csv(OUTPUT / "model_comparison_reserved_test.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(OUTPUT / "precision_recall_reserved_test.csv", index=False)

    LOCAL_RESULTS.mkdir(exist_ok=True)
    predictions.to_csv(LOCAL_RESULTS / "reserved_test_predictions.csv", index=False)
    print(f"Refit on {len(partitions['development']):,} development patients.")
    print(f"Reserved test: {len(test_y):,} patients, {test_y.sum():,} early readmissions.")
    print(table[["model", "average_precision", "precision", "recall", "f1"]].to_string(index=False))
    print(f"Saved final metrics and precision–recall data to {OUTPUT}/.")


if __name__ == "__main__":
    main()
