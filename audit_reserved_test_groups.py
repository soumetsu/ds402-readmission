"""Summarize reserved test errors across age, race, and gender."""

import json
from pathlib import Path

import pandas as pd
from statsmodels.stats.proportion import proportion_confint


PREDICTIONS = Path("results/reserved_test_predictions.csv")
OUTPUT = Path("report_outputs")
GROUP_FIELDS = ("age", "race", "gender")
MINIMUM_POSITIVES_FOR_COMPARISON = 20


def main():
    predictions = pd.read_csv(PREDICTIONS, keep_default_na=False)
    settings = json.loads((OUTPUT / "model_settings_development.json").read_text(encoding="utf-8"))
    overall = pd.read_csv(OUTPUT / "model_comparison_reserved_test.csv").set_index("model")
    if len(predictions) != overall.loc["constant_score", "patients"]:
        raise ValueError("Prediction count differs from the reserved test summary.")

    rows = []
    for name, config in settings["models"].items():
        flag_field = f"{name}_flag"
        if not predictions[flag_field].isin([0, 1]).all() or not predictions["early_readmission"].isin([0, 1]).all():
            raise ValueError("Predictions and outcomes must use binary labels.")
        for field in GROUP_FIELDS:
            labels = predictions[field].str.strip().replace({"?": "Unknown", "": "Unknown"})
            counts_by_group = []
            for group, patients in predictions.groupby(labels, sort=True):
                target = patients["early_readmission"].eq(1)
                flag = patients[flag_field].eq(1)
                n = len(patients)
                positives = int(target.sum())
                misses = int((target & ~flag).sum())
                hits = positives - misses
                false_alarms = int((~target & flag).sum())
                true_negatives = n - positives - false_alarms
                counts = {
                    "true_positive": hits,
                    "false_negative": misses,
                    "false_positive": false_alarms,
                    "true_negative": true_negatives,
                }
                counts_by_group.append(counts)
                low, high = proportion_confint(misses, positives, method="wilson") if positives else (None, None)
                rows.append({
                    "partition": "reserved_test",
                    "model": name,
                    "cutoff": config["cutoff"],
                    "attribute": field,
                    "group": group,
                    "patients": n,
                    "early_readmissions": positives,
                    "observed_readmission_rate": positives / n,
                    "flagged": int(flag.sum()),
                    "flag_rate": float(flag.mean()),
                    **counts,
                    "false_negative_rate": misses / positives if positives else None,
                    "fnr_ci_95_lower": low,
                    "fnr_ci_95_upper": high,
                    "fewer_than_20_positives": positives < MINIMUM_POSITIVES_FOR_COMPARISON,
                })
            for metric in ("true_positive", "false_negative", "false_positive", "true_negative"):
                if sum(count[metric] for count in counts_by_group) != overall.loc[name, metric]:
                    raise ValueError(f"{field} group counts do not match {name}'s reserved test results.")

    table = pd.DataFrame(rows)
    path = OUTPUT / "group_error_audit_reserved_test.csv"
    table.to_csv(path, index=False)
    print(f"Audited {len(predictions):,} reserved patients across age, race, and gender.")
    print(f"Saved {len(table)} model-by-group rows to {path}.")


if __name__ == "__main__":
    main()
