"""Count missed readmissions by age, race, and gender on the reserved test."""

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
    if not predictions["early_readmission"].isin([0, 1]).all():
        raise ValueError("Readmission outcomes must be 0 or 1.")

    rows = []
    for name, config in settings["models"].items():
        flag_field = f"{name}_flag"
        if not predictions[flag_field].isin([0, 1]).all():
            raise ValueError(f"Prediction flags for {name} must be 0 or 1.")
        for field in GROUP_FIELDS:
            labels = predictions[field].str.strip().replace({"?": "Unknown", "": "Unknown"})
            counts_by_group = []
            for group, patients in predictions.groupby(labels, sort=True):
                readmitted = patients["early_readmission"].eq(1)
                flagged = patients[flag_field].eq(1)
                group_size = len(patients)
                early_returns = int(readmitted.sum())
                missed_returns = int((readmitted & ~flagged).sum())
                false_alarms = int((~readmitted & flagged).sum())
                counts = {
                    "true_positive": early_returns - missed_returns,
                    "false_negative": missed_returns,
                    "false_positive": false_alarms,
                    "true_negative": group_size - early_returns - false_alarms,
                }
                counts_by_group.append(counts)

                # A missed-return rate needs at least one recorded early return.
                miss_rate = lower = upper = None
                if early_returns:
                    miss_rate = missed_returns / early_returns
                    lower, upper = proportion_confint(missed_returns, early_returns, method="wilson")

                rows.append({
                    "partition": "reserved_test",
                    "model": name,
                    "cutoff": config["cutoff"],
                    "attribute": field,
                    "group": group,
                    "patients": group_size,
                    "early_readmissions": early_returns,
                    "observed_readmission_rate": early_returns / group_size,
                    "flagged": int(flagged.sum()),
                    "flag_rate": float(flagged.mean()),
                    **counts,
                    "false_negative_rate": miss_rate,
                    "fnr_ci_95_lower": lower,
                    "fnr_ci_95_upper": upper,
                    "fewer_than_20_positives": early_returns < MINIMUM_POSITIVES_FOR_COMPARISON,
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
