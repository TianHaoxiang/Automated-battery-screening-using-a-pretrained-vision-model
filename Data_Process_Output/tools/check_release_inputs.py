#!/usr/bin/env python3
"""Read-only checks for published cycle labels, data placement, and split identity."""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "Data_Process_Output" / "data" / "soh_classification_results_portable.csv"
SPLIT = ROOT / "Model_Output" / "data" / "stability_fold1_split_indices.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=os.environ.get("BATTERY_SOH_DINO_DATA_ROOT", ""))
    parser.add_argument("--skip-paths", action="store_true", help="Check metadata without downloaded data")
    parser.add_argument("--require-npz", action="store_true", help="Require charge and discharge AMOTF NPZ for each row")
    parser.add_argument("--require-cell-disjoint", action="store_true", help="Fail on cell overlap between split partitions")
    args = parser.parse_args()
    errors = []
    with LABELS.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    print(f"labels: {len(rows):,} rows; {len({r['sample_id'] for r in rows}):,} unique sample IDs")
    print("classes:", dict(Counter(r["assigned_class"] for r in rows)))
    mismatch = []
    for i, row in enumerate(rows):
        try:
            soh = float(row["soh"])
        except ValueError:
            mismatch.append(i)
            continue
        expected = "A" if soh <= 0.8 else "B" if soh <= 0.9 else "C"
        if row["assigned_class"] != expected:
            mismatch.append(i)
    print("SOH boundary mismatches:", len(mismatch))
    if mismatch:
        errors.append("SOH boundary mismatches")
    if len({r["sample_id"] for r in rows}) != len(rows):
        errors.append("duplicate sample IDs")

    with SPLIT.open(encoding="utf-8") as handle:
        split = json.load(handle)
    partitions = {}
    for name in ("train_idx", "val_idx", "test_idx"):
        values = split.get(name, [])
        valid = all(type(i) is int and 0 <= i < len(rows) for i in values)
        print(f"{name}: {len(values):,} indices; in range: {valid}")
        if not valid or len(values) != len(set(values)):
            errors.append(f"invalid or repeated indices in {name}")
        partitions[name] = set(i for i in values if type(i) is int and 0 <= i < len(rows))
    seen = set().union(*partitions.values())
    print(f"split coverage: {len(seen):,}/{len(rows):,} rows")
    if len(seen) != len(rows) or sum(map(len, partitions.values())) != len(rows):
        errors.append("split has missing or repeated rows")
    for a, b in (("train_idx", "val_idx"), ("train_idx", "test_idx"), ("val_idx", "test_idx")):
        cells_a = {rows[i]["matched_cell_id"] for i in partitions[a] if rows[i]["matched_cell_id"]}
        cells_b = {rows[i]["matched_cell_id"] for i in partitions[b] if rows[i]["matched_cell_id"]}
        overlap = cells_a & cells_b
        print(f"{a}/{b}: {len(overlap)} shared cell IDs")
        if overlap and args.require_cell_disjoint:
            errors.append(f"cell overlap in {a}/{b}")

    if not args.skip_paths:
        if not args.data_root:
            errors.append("set BATTERY_SOH_DINO_DATA_ROOT or pass --data-root")
        else:
            base = Path(args.data_root).expanduser().resolve()
            missing = []
            npz_missing = 0
            for row in rows:
                rel = Path(row["original_path"])
                path = rel if rel.is_absolute() else base / rel
                if not path.is_dir() and not rel.is_absolute():
                    prefix = Path("no_title_outputs") / "features"
                    try:
                        tail = rel.relative_to(prefix)
                    except ValueError:
                        pass
                    else:
                        current = base / "Data" / "Data_Process_Output" / "features" / tail
                        if current.is_dir():
                            path = current
                if not path.is_dir():
                    if len(missing) < 5:
                        missing.append(str(rel))
                    continue
                if not ((path / "amotf" / "amotf_charge.npz").is_file() and
                        (path / "amotf" / "amotf_discharge.npz").is_file()):
                    npz_missing += 1
            print("missing sample directories (first five):", missing)
            print("present samples missing paired AMOTF NPZ:", npz_missing)
            if missing:
                errors.append("sample directories missing; inspect data-root placement")
            if args.require_npz and npz_missing:
                errors.append("paired AMOTF NPZ missing")
    if errors:
        print("CHECK FAILED:", "; ".join(errors))
        return 1
    print("Metadata checks passed. Cell overlap counts above remain a scientific audit finding.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
