"""Summarize primary diagnosis groups and readmission rates on development data."""

import csv
from collections import Counter
from pathlib import Path

from summarize_cohort import development_encounters


DATA = Path("data/diabetic_data.csv")
MANIFEST = Path("data/split_manifest.csv")
OUTPUT = Path("report_outputs/diagnosis_summary_development.csv")

# Strack et al. (2014) primary diagnosis groups, https://doi.org/10.1155/2014/781670
# Classify numeric ICD-9 codes by the digits before the decimal point.
GROUP_RULES = (
    ("Circulatory", 390, 459, 785),
    ("Respiratory", 460, 519, 786),
    ("Digestive", 520, 579, 787),
    ("Genitourinary", 580, 629, 788),
    ("Diabetes", 250, 250, None),
    ("Injury", 800, 999, None),
    ("Musculoskeletal", 710, 739, None),
    ("Neoplasms", 140, 239, None),
)


def diagnosis_group(raw_code):
    code = raw_code.strip().upper()
    if code in {"", "?"}:
        return "Unknown"
    if code.startswith(("V", "E")):
        return "Other"
    base = int(code.split(".", maxsplit=1)[0])
    for group, first, last, extra in GROUP_RULES:
        if first <= base <= last or base == extra:
            return group
    return "Other"


def main():
    patients = Counter()
    positives = Counter()
    for row in development_encounters(DATA, MANIFEST):
        group = diagnosis_group(row["diag_1"])
        patients[group] += 1
        positives[group] += row["readmitted"] == "<30"

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(["diagnosis_group", "patients", "early_readmissions", "percent_early_readmitted"])
        for group in sorted(patients):
            writer.writerow([
                group, patients[group], positives[group],
                f"{100 * positives[group] / patients[group]:.4f}",
            ])
    print(f"Development patients: {patients.total():,}")
    print(f"Diagnosis groups observed: {len(patients)}")
    print(f"Saved aggregate summary to {OUTPUT}")


if __name__ == "__main__":
    main()
