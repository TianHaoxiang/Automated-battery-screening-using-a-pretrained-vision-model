#!/usr/bin/env python3
"""Copy verified historical PNG/AMOTF assets onto matching regenerated curves.

This supplies model inputs for a release draft. It never claims that the image
or AMOTF encoding was freshly rerun; each copied file retains its provenance.
"""

import argparse
import csv
import gzip
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path


ASSETS = ("charge.png", "discharge.png", "amotf/amotf_charge.npz", "amotf/amotf_discharge.npz")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_asset(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    if path.suffix == ".png":
        with path.open("rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"Invalid PNG signature: {path}")
    elif path.suffix == ".npz":
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Corrupt NPZ: {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--historical-features-root", required=True, type=Path)
    ap.add_argument("--regenerated-features-root", required=True, type=Path)
    ap.add_argument("--audit-dir", required=True, type=Path)
    args = ap.parse_args()
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.labels.open(newline="", encoding="utf-8") as source, gzip.open(
        args.audit_dir / "historical_model_inputs.csv.gz", "wt", newline="", encoding="utf-8"
    ) as target:
        writer = csv.writer(target)
        writer.writerow(["dataset", "sample_id", "asset", "sha256", "bytes", "provenance"])
        for row in csv.DictReader(source):
            match = re.search(r"(?:^|/)features/([^/]+)/", row["original_path"].replace("\\", "/"))
            if match is None:
                raise ValueError(f"Cannot locate dataset in {row['original_path']}")
            dataset, sample_id = match.group(1), row["sample_id"]
            relative = Path(dataset) / "samples" / sample_id
            historical = args.historical_features_root / relative
            regenerated = args.regenerated_features_root / relative
            if not regenerated.joinpath("curve.csv").is_file():
                raise FileNotFoundError(regenerated / "curve.csv")
            if sha256(regenerated / "curve.csv") != sha256(historical / "curve.csv"):
                raise ValueError(f"Regenerated curve differs from historical reference: {sample_id}")
            for asset in ASSETS:
                src = historical / asset
                dst = regenerated / asset
                check_asset(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    raise FileExistsError(dst)
                shutil.copy2(src, dst)
                source_hash = sha256(src)
                if sha256(dst) != source_hash:
                    raise ValueError(f"Copied asset checksum mismatch: {dst}")
                writer.writerow([dataset, sample_id, asset, source_hash, dst.stat().st_size, "historical_local_processed_sample"])
                count += 1
    summary = {"final_samples": count // len(ASSETS), "copied_assets": count, "source": str(args.historical_features_root),
               "destination": str(args.regenerated_features_root), "all_curves_identical_before_copy": True,
               "assets_regenerated": False}
    (args.audit_dir / "historical_model_inputs_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if count == 20225 * len(ASSETS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
