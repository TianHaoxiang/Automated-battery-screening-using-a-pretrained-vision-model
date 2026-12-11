#!/usr/bin/env python3
"""Compare all final-cohort extracted curves byte for byte with a reference tree."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path


def sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--features-root", required=True, type=Path)
    ap.add_argument("--reference-features-root", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"rows": 0, "identical": 0, "different": 0, "missing_current": 0, "missing_reference": 0}
    with args.labels.open(newline="", encoding="utf-8") as source, (
        args.out_dir / "curve_file_comparison.csv"
    ).open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["dataset", "sample_id", "current_sha256", "reference_sha256", "identical"])
        for row in csv.DictReader(source):
            match = re.search(r"(?:^|/)features/([^/]+)/", row["original_path"].replace("\\", "/"))
            if match is None:
                raise ValueError(f"Cannot locate dataset in original_path for {row['sample_id']}")
            dataset, sample_id = match.group(1), row["sample_id"]
            current = sha256(args.features_root / dataset / "samples" / sample_id / "curve.csv")
            reference = sha256(args.reference_features_root / dataset / "samples" / sample_id / "curve.csv")
            identical = bool(current and current == reference)
            counts["rows"] += 1
            counts["identical" if identical else "different"] += 1
            counts["missing_current"] += int(not current)
            counts["missing_reference"] += int(not reference)
            writer.writerow([dataset, sample_id, current, reference, int(identical)])
    (args.out_dir / "curve_file_comparison_summary.json").write_text(
        json.dumps(counts, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(counts, indent=2))
    return 0 if counts["rows"] == 20225 and counts["identical"] == 20225 else 1


if __name__ == "__main__":
    raise SystemExit(main())
