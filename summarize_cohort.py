"""Write aggregate counts for the revised cohort and preserved patient split."""

import argparse
import csv
from collections import Counter
from pathlib import Path


EXCLUDED_DISCHARGES = {11, 13, 14, 19, 20, 21}
PARTITIONS = {"train": "development", "validation": "development",
              "test_reserved": "reserved_test"}


def load_assignments(manifest_path):
    assignments = {}
    with manifest_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            patient = row["patient_nbr"]
            split = row["split"]
            if split not in PARTITIONS:
                raise ValueError(f"Unexpected saved split: {split}")
            if assignments.setdefault(patient, split) != split:
                raise ValueError("A patient has conflicting saved split assignments.")

    return assignments


def select_encounters(data_path):
    selected = {}
    encounter_ids = set()
    with data_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            encounter = int(row["encounter_id"])
            if encounter in encounter_ids:
                raise ValueError("The source file contains duplicate encounter IDs.")
            encounter_ids.add(encounter)
            if row["readmitted"] not in {"<30", ">30", "NO"}:
                raise ValueError("The source file contains an unexpected outcome label.")
            patient = row["patient_nbr"]
            if patient not in selected or encounter < int(selected[patient]["encounter_id"]):
                selected[patient] = row
    return selected, len(encounter_ids)


def partitioned_encounters(data_path, manifest_path):
    assignments = load_assignments(manifest_path)
    selected, _ = select_encounters(data_path)
    for patient, row in selected.items():
        if int(row["discharge_disposition_id"]) in EXCLUDED_DISCHARGES:
            continue
        if patient not in assignments:
            raise ValueError("An included patient is missing a saved split assignment.")
        yield PARTITIONS[assignments[patient]], row


def development_encounters(data_path, manifest_path):
    for partition, row in partitioned_encounters(data_path, manifest_path):
        if partition == "development":
            yield row


def summarize(data_path, manifest_path):
    assignments = load_assignments(manifest_path)
    selected, raw_count = select_encounters(data_path)

    counts = Counter()
    exclusions = 0
    positives = 0
    for patient, row in selected.items():
        if int(row["discharge_disposition_id"]) in EXCLUDED_DISCHARGES:
            exclusions += 1
            continue
        if patient not in assignments:
            raise ValueError("An included patient is missing a saved split assignment.")
        counts[PARTITIONS[assignments[patient]]] += 1
        positives += row["readmitted"] == "<30"

    included = sum(counts.values())
    if not included:
        raise ValueError("No eligible patients remain.")
    return {
        "raw_encounters": raw_count,
        "patients_selected_by_minimum_encounter_id": len(selected),
        "death_or_hospice_exclusions": exclusions,
        "included_patients": included,
        "early_readmissions": positives,
        "early_readmission_percent": round(100 * positives / included, 4),
        "development_patients": counts["development"],
        "reserved_test_patients": counts["reserved_test"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/diabetic_data.csv"))
    parser.add_argument(
        "--manifest", type=Path,
        default=Path("data/split_manifest.csv"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("report_outputs/cohort_summary.csv"),
    )
    args = parser.parse_args()
    summary = summarize(args.data, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(["measure", "value"])
        writer.writerows(summary.items())
    for measure, value in summary.items():
        print(f"{measure}: {value}")
    print(f"Saved aggregate summary to {args.output}")
