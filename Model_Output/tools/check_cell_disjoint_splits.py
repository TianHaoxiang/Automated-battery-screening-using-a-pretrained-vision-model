#!/usr/bin/env python3
"""Independently validate row coverage and cell isolation in the five-fold files."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels_csv", type=Path, default=Path("Data_Process_Output/data/soh_classification_results_portable.csv"))
    parser.add_argument("--splits_dir", type=Path, default=Path("Model_Output/data/cell_disjoint_5fold"))
    parser.add_argument("--alternate-labels-csv", type=Path,
                        help="Alternate NPZ paths with unchanged ordered sample metadata")
    args = parser.parse_args()
    raw = args.labels_csv.read_bytes()
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    manifest = json.loads((args.splits_dir / "manifest.json").read_text())
    problems = []
    if manifest.get("labels_sha256") != hashlib.sha256(raw).hexdigest():
        problems.append("labels CSV checksum differs from split manifest")
    if len(rows) != manifest.get("n_rows"):
        problems.append("row count differs from manifest")
    if len({row["matched_cell_id"] for row in rows}) != manifest.get("n_cells"):
        problems.append("cell count differs from manifest")
    if args.alternate_labels_csv:
        with args.alternate_labels_csv.open(newline="", encoding="utf-8-sig") as handle:
            alternate_rows = list(csv.DictReader(handle))
        identity_columns = (
            "sample_id", "matched_cell_id", "cycle_index", "nominal_capacity",
            "measured_capacity", "soh", "assigned_class",
        )
        if len(alternate_rows) != len(rows):
            problems.append("alternate input has a different sample count")
        else:
            for index, (expected, alternate) in enumerate(zip(rows, alternate_rows)):
                if any(expected.get(column) != alternate.get(column) for column in identity_columns):
                    problems.append(f"alternate input changes sample identity or labels at row {index}")
                    break
    test_rows = Counter()
    test_cells = Counter()
    for fold in range(5):
        split = json.loads((args.splits_dir / f"fold_{fold}" / "split_indices.json").read_text())
        subsets = {}
        for name in ("train", "val", "test"):
            values = split[f"{name}_idx"]
            if any(type(index) is not int or not 0 <= index < len(rows) for index in values):
                problems.append(f"fold {fold}: {name} has invalid indices")
                continue
            if len(values) != len(set(values)):
                problems.append(f"fold {fold}: {name} has repeated rows")
            subsets[name] = values
        if len(subsets) != 3:
            continue
        flat = [index for values in subsets.values() for index in values]
        if len(flat) != len(rows) or set(flat) != set(range(len(rows))):
            problems.append(f"fold {fold}: row coverage or exclusivity failed")
        cells = {name: {rows[index]["matched_cell_id"] for index in values} for name, values in subsets.items()}
        shared_cells = 0
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            shared_cells += len(cells[left] & cells[right])
            if cells[left] & cells[right]:
                problems.append(f"fold {fold}: {left}/{right} share cell IDs")
        if any(not all(label in {rows[index]["assigned_class"] for index in values} for label in "ABC") for values in subsets.values()):
            problems.append(f"fold {fold}: missing class in a partition")
        test_rows.update(subsets["test"])
        test_cells.update(cells["test"])
        print(f"fold {fold}: rows {list(map(len, subsets.values()))}; cells {list(map(len, cells.values()))}; shared cells {shared_cells}")
    if test_rows != Counter(range(len(rows))):
        problems.append("test folds do not contain every row exactly once")
    if set(test_cells) != {row["matched_cell_id"] for row in rows} or any(count != 1 for count in test_cells.values()):
        problems.append("test folds do not contain every cell exactly once")
    if problems:
        for problem in problems:
            print("FAIL:", problem)
        return 1
    print(f"PASS: {len(rows):,} rows and {len(test_cells)} cells; zero within-fold cell overlap; every row and cell tested once")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
