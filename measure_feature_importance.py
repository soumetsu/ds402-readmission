"""Measure how the fixed classifiers rely on each original predictor."""

from math import isclose

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

from evaluate_reserved_test import fit_saved_models, load_saved_cohort
from train_development_models import OUTPUT, SEED, prediction_data


REPEATS = 20


def main():
    config, partitions = load_saved_cohort()
    models = fit_saved_models(config, partitions["development"])
    features, target = prediction_data(partitions["reserved_test"])
    final_results = pd.read_csv(OUTPUT / "model_comparison_reserved_test.csv").set_index("model")
    rows = []
    for name, model in models.items():
        baseline = average_precision_score(target, model.predict_proba(features)[:, 1])
        if not isclose(baseline, final_results.loc[name, "average_precision"], abs_tol=1e-10):
            raise ValueError(f"{name} does not reproduce the saved reserved-test average precision.")
        print(f"Measuring permutation importance for {name}...", flush=True)
        importance = permutation_importance(
            model, features, target, scoring="average_precision",
            n_repeats=REPEATS, random_state=SEED,
        )
        for feature, mean_drop, std_drop in zip(
            features.columns, importance.importances_mean, importance.importances_std,
        ):
            rows.append({
                "partition": "reserved_test",
                "model": name,
                "feature": feature,
                "patients": len(target),
                "unshuffled_average_precision": baseline,
                "mean_average_precision_drop": mean_drop,
                "std_average_precision_drop": std_drop,
                "repeats": REPEATS,
                "seed": SEED,
            })
    table = pd.DataFrame(rows).sort_values(
        ["model", "mean_average_precision_drop"], ascending=[True, False],
    )
    path = OUTPUT / "feature_importance_reserved_test.csv"
    table.to_csv(path, index=False)
    print(table[["model", "feature", "mean_average_precision_drop"]].to_string(index=False))
    print(f"Saved {len(table)} model-by-feature rows to {path}.")


if __name__ == "__main__":
    main()
