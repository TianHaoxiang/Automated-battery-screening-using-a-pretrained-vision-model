#!/usr/bin/env python3
"""Point the ordered manuscript labels at an existing alternate AMOTF NPZ set.

The output retains every sample ID, cell ID, cycle index, SOH, and class in the
same order. Only original_path is changed. This is for comparing previously
generated input variants; it does not regenerate or modify either AMOTF set.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LABELS = ROOT / "Data_Process_Output" / "data" / "soh_classification_results_portable.csv"


def _dataset_from_original_path(original_path: str, sample_id: str) -> str:
    parts = Path(original_path.replace("\\", "/")).parts
    try:
        marker = parts.index("samples")
    except ValueError as exc:
        raise ValueError(f"Sample path has no samples/ component: {original_path}") from exc
    if marker < 1 or marker + 1 >= len(parts) or parts[marker + 1] != sample_id:
        raise ValueError(f"Sample path does not match sample ID: {sample_id}")
    return parts[marker - 1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True,
                        help="Existing <dataset>/samples/<sample_id>/amotf/ NPZ tree")
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--labels-csv", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--reference-labels-csv", type=Path,
                        help="Optional variant label table for sample ID and class comparison")
    args = parser.parse_args()

    source = args.labels_csv.expanduser().resolve(strict=True)
    variant_root = args.input_root.expanduser().resolve(strict=True)
    output = args.output_csv.expanduser().resolve()
    if not variant_root.is_dir():
        parser.error(f"Input root is not a directory: {variant_root}")
    if output == source or (args.reference_labels_csv and output == args.reference_labels_csv.expanduser().resolve()):
        parser.error("Output must be separate from the input labels")
    if output.exists():
        parser.error(f"Output already exists: {output}")

    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    required = {"sample_id", "original_path", "matched_cell_id", "cycle_index", "soh", "assigned_class"}
    if not required.issubset(fields):
        parser.error(f"Source labels are missing columns: {sorted(required - set(fields))}")
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        parser.error("Source labels are empty or have duplicate sample IDs")

    if args.reference_labels_csv:
        reference = args.reference_labels_csv.expanduser().resolve(strict=True)
        with reference.open(newline="", encoding="utf-8-sig") as handle:
            reference_rows = list(csv.DictReader(handle))
        expected = [(row["sample_id"], row["assigned_class"]) for row in rows]
        observed = [(row["sample_id"], row["assigned_class"]) for row in reference_rows]
        if expected != observed:
            parser.error("Reference labels differ in sample ID order or class; refusing to remap")

    missing = []
    for row in rows:
        sample_id = row["sample_id"]
        dataset = _dataset_from_original_path(row["original_path"], sample_id)
        sample_dir = variant_root / dataset / "samples" / sample_id
        if not all((sample_dir / "amotf" / f"amotf_{phase}.npz").is_file()
                   for phase in ("charge", "discharge")):
            missing.append(sample_id)
        row["original_path"] = str(sample_dir)
    if missing:
        parser.error(f"Missing paired AMOTF NPZ for {len(missing)} samples; first: {missing[:5]}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows):,} ordered samples to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
