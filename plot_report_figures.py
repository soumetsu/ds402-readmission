"""Recreate the five Word report figures from the saved aggregate CSVs."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FixedFormatter, MultipleLocator, PercentFormatter


REPORT_OUTPUTS = Path(__file__).resolve().parent / "report_outputs"
FIGURES = REPORT_OUTPUTS / "recreated_figures"
BLUE, BROWN, GRAY = "#17466b", "#b5512a", "#54616d"


def rows(name):
    with (REPORT_OUTPUTS / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def save(fig, filename):
    path = FIGURES / filename
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved {path.relative_to(REPORT_OUTPUTS.parent)}")


def plot_cohort_flow():
    cohort = {r["measure"]: r["value"] for r in rows("cohort_summary.csv")}

    def count(key):
        return f"{int(cohort[key]):,}"

    fig, ax = plt.subplots(figsize=(6.2, 3.05), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, title, detail, fill="#eef3f7"):
        ax.text(x, y, f"{title}\n{detail}", ha="center", va="center", fontsize=10,
                color="#172b3b", linespacing=1.25,
                bbox={"boxstyle": "round,pad=0.5", "facecolor": fill, "edgecolor": "#8599a8"})

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "lw": 1, "color": GRAY})

    box(.5, .90, f"{count('raw_encounters')} encounter records", "Raw UCI dataset")
    box(.5, .65, f"{count('patients_selected_by_minimum_encounter_id')} patients", "One lowest-ID encounter per patient")
    box(.5, .37, f"{count('included_patients')} included patients", f"{count('early_readmissions')} early readmissions ({float(cohort['early_readmission_percent']):.2f}%)", "#dbeaf4")
    box(.22, .08, f"{count('development_patients')} development", "Model selection and fitting")
    box(.78, .08, f"{count('reserved_test_patients')} reserved test", "Held-out evaluation")
    arrow((.5,.82),(.5,.735))
    arrow((.5,.57),(.5,.452))
    arrow((.44,.286),(.245,.167))
    arrow((.56,.286),(.755,.167))
    ax.text(.525, .505, f"Exclude {count('death_or_hospice_exclusions')} death or hospice discharges", va="center", fontsize=9, color=GRAY)
    save(fig, "cohort_flow.png")


def plot_adjusted_diagnosis_odds():
    odds = [r for r in rows("adjusted_diagnosis_odds_ratios_development.csv") if r["ci_95_lower"]]
    odds.sort(key=lambda r: float(r["adjusted_odds_ratio_vs_diabetes"]))
    fig, ax = plt.subplots(figsize=(6.2, 2.65), layout="constrained")
    estimate = np.array([float(r["adjusted_odds_ratio_vs_diabetes"]) for r in odds])
    lower = np.array([float(r["ci_95_lower"]) for r in odds])
    upper = np.array([float(r["ci_95_upper"]) for r in odds])
    y = range(len(odds))
    ax.axvline(1, color=GRAY, linestyle="--", linewidth=1)
    ax.errorbar(estimate, list(y), xerr=np.array([estimate - lower, upper - estimate]),
                fmt="o", markersize=4, capsize=2, color=BLUE, linewidth=1.25)
    ax.set_yticks(list(y), [r["diagnosis_group"] for r in odds], fontsize=9)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(.61, 1.39)
    ax.xaxis.set_major_locator(FixedLocator([.65, .8, 1, 1.2, 1.35]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.65", "0.80", "1.00", "1.20", "1.35"]))
    ax.minorticks_off()
    ax.set_xlabel("Adjusted odds ratio relative to diabetes", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", linewidth=.5, alpha=.25)
    ax.set_axisbelow(True)
    save(fig, "adjusted_diagnosis_odds_ratios.png")


def plot_precision_recall():
    metrics = {row["model"]: row for row in rows("model_comparison_reserved_test.csv")}
    points = defaultdict(list)
    for row in rows("precision_recall_reserved_test.csv"):
        points[row["model"]].append((float(row["recall"]), float(row["precision"])))

    fig, ax = plt.subplots(figsize=(6.0, 2.7), layout="constrained")
    for model, label, color, linestyle in [
        ("logistic_regression", "Logistic regression", "#134b72", "-"),
        ("decision_tree", "Decision tree", "#a94923", "--"),
    ]:
        recall, precision = zip(*reversed(points[model]))
        ap = float(metrics[model]["average_precision"])
        ax.step(recall, precision, where="pre", label=f"{label} (AP {ap:.3f})",
                color=color, linestyle=linestyle, linewidth=1.6)
    baseline = float(metrics["constant_score"]["average_precision"])
    ax.axhline(baseline, label=f"Constant-score baseline ({baseline:.1%})",
               color="#62656a", linewidth=1.2, linestyle=":")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", ylabel="Precision")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.6, alpha=0.25)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    save(fig, "precision_recall_reserved_test.png")


def plot_age_audit():
    audit_file = "group_error_audit_reserved_test.csv"
    if not (REPORT_OUTPUTS / audit_file).exists():
        audit_file = "group_error_audit_shared.csv"
    ages = [r for r in rows(audit_file) if r["attribute"] == "age" and r["false_negative_rate"]]
    fig, ax = plt.subplots(figsize=(6.2, 3.05), layout="constrained")
    labels = []
    for model, display, color, offset, marker in [
        ("logistic_regression", "Logistic regression", BLUE, -.12, "o"),
        ("decision_tree", "Decision tree", BROWN, .12, "s"),
    ]:
        records = [r for r in ages if r["model"] == model]
        rate = np.array([float(r["false_negative_rate"]) for r in records])
        lower = np.array([float(r["fnr_ci_95_lower"]) for r in records])
        upper = np.array([float(r["fnr_ci_95_upper"]) for r in records])
        x = np.arange(len(records))
        ax.errorbar(x + offset, rate, yerr=np.array([rate - lower, upper - rate]),
                    fmt=marker, markersize=4.2, capsize=2, color=color, linewidth=1.05, label=display)
        labels = []
        for r in records:
            low, high = (int(i) for i in r["group"][1:-1].split("-"))
            labels.append(f"{low}–{high - 1}\n(n={int(r['early_readmissions'])})")
    ax.set_xticks(np.arange(len(labels)), labels, fontsize=8.5)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set(ylim=(0,1.05), ylabel="Missed early returns", xlabel="Age group and number of recorded early returns")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=.5, alpha=.25)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, fontsize=9, ncol=2)
    save(fig, "age_missed_readmissions_reserved_test.png")


def plot_feature_importance():
    values = {(row["model"], row["feature"]): row for row in rows("feature_importance_reserved_test.csv")}

    features = [
        ("number_inpatient", "Prior inpatient visits"),
        ("time_in_hospital", "Length of stay"),
        ("diagnosis_group", "Primary diagnosis group"),
        ("age", "Age group"),
        ("num_procedures", "Procedure count"),
    ]
    positions = np.arange(len(features))
    fig, ax = plt.subplots(figsize=(6.2, 2.8), layout="constrained")
    for name, label, color, offset, hatch in (
        ("logistic_regression", "Logistic regression", "#17466b", -.17, ""),
        ("decision_tree", "Decision tree", "#b5512a", .17, "//"),
    ):
        records = [values[name, feature] for feature, _ in features]
        means = [100 * float(row["mean_average_precision_drop"]) for row in records]
        deviations = [100 * float(row["std_average_precision_drop"]) for row in records]
        ax.barh(positions + offset, means, height=.31, xerr=deviations, label=label,
                color=color, edgecolor=color, hatch=hatch,
                error_kw={"ecolor": "#333333", "elinewidth": .9, "capsize": 2})
    ax.set_yticks(positions, [label for _, label in features], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Average precision drop (percentage points)", fontsize=10)
    ax.set_xlim(0, 4.2)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", linewidth=.5, alpha=.25)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    save(fig, "feature_importance_reserved_test.png")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_cohort_flow()
    plot_adjusted_diagnosis_odds()
    plot_precision_recall()
    plot_age_audit()
    plot_feature_importance()


if __name__ == "__main__":
    main()
