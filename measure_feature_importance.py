"""Shuffle each predictor and measure how much test average precision drops."""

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
    test_features, test_outcomes = prediction_data(partitions["reserved_test"])
    metrics_path = OUTPUT / "model_comparison_reserved_test.csv"
    saved_average_precision = pd.read_csv(metrics_path, index_col="model")["average_precision"]

    rows = []
    for name, model in models.items():
        test_scores = model.predict_proba(test_features)[:, 1]
        original_ap = average_precision_score(test_outcomes, test_scores)
        if not isclose(original_ap, saved_average_precision[name], abs_tol=1e-10):
            raise ValueError(f"{name} does not reproduce the saved reserved-test average precision.")

        print(f"Measuring permutation importance for {name}...", flush=True)
        # Shuffle the inputs before preprocessing so each result covers one original column.
        importance = permutation_importance(
            model,
            test_features,
            test_outcomes,
            scoring="average_precision",
            n_repeats=REPEATS,
            random_state=SEED,
        )
        for feature, mean_drop, std_drop in zip(
            test_features.columns,
            importance.importances_mean,
            importance.importances_std,
        ):
            rows.append({
                "partition": "reserved_test",
                "model": name,
                "feature": feature,
                "patients": len(test_outcomes),
                "unshuffled_average_precision": original_ap,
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
