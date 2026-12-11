#!/usr/bin/env python3
"""Build a separate cycle-filtered raw-data copy for the final 20,225 rows.

The published archive and original source tree are read only. The final labels
define the retained cohort; this tool does not infer that cohort independently.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cell_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def cycle_number(value: str):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or abs(f - round(f)) > 1e-6:
        return None
    return int(round(f))


def source_path(root: Path, archive_member: str) -> Path:
    prefix = "Battery_Archive/"
    if not archive_member.startswith(prefix):
        raise ValueError(f"Unexpected archive member: {archive_member}")
    return root / archive_member[len(prefix):]


def filter_file(src: Path, dst: Path, keep: set) -> dict:
    dst.parent.mkdir(parents=True, exist_ok=True)
    source_rows = kept_rows = invalid_rows = 0
    kept_cycles = set()
    with src.open("r", encoding="utf-8-sig", errors="replace", newline="") as fin, dst.open(
        "w", encoding="utf-8", newline=""
    ) as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        header = next(reader)
        cycle_columns = [i for i, name in enumerate(header) if name.strip().lower() == "cycle_index"]
        if len(cycle_columns) != 1:
            raise ValueError(f"Expected one Cycle_Index column in {src}")
        pos = cycle_columns[0]
        writer.writerow(header)
        for row in reader:
            source_rows += 1
            cycle = cycle_number(row[pos] if pos < len(row) else "")
            if cycle is None:
                invalid_rows += 1
            elif cycle in keep:
                writer.writerow(row)
                kept_rows += 1
                kept_cycles.add(cycle)
    return {
        "source_rows": source_rows,
        "kept_rows": kept_rows,
        "removed_rows": source_rows - kept_rows,
        "invalid_cycle_index_rows": invalid_rows,
        "kept_cycle_count": len(kept_cycles),
        "missing_selected_cycles": sorted(keep - kept_cycles),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-root", required=True, type=Path, help="Original Battery_Archive directory")
    ap.add_argument("--destination", required=True, type=Path, help="New Data/Raw_Data/Battery_Archive directory")
    ap.add_argument("--index", required=True, type=Path, help="Fresh full extraction index_samples.csv")
    ap.add_argument("--final", required=True, type=Path, help="Final 20,225-row labels CSV")
    ap.add_argument("--cell-manifest", required=True, type=Path)
    ap.add_argument("--backup-archive", required=True, type=Path)
    ap.add_argument("--audit-dir", required=True, type=Path)
    args = ap.parse_args()
    if args.destination.exists() or args.audit_dir.exists():
        ap.error("destination and audit-dir must be new paths; no existing data is overwritten")
    if not args.backup_archive.is_file():
        ap.error("backup archive is missing")
    backup_hash = digest(args.backup_archive)
    if backup_hash != "bb46f5ee232b0d9a36e2f8dc513bfd548b13f59bc9db9f1163ac9bd8843e40a8":
        ap.error("backup archive checksum differs from the verified published source")

    with args.final.open(newline="", encoding="utf-8") as f:
        final = list(csv.DictReader(f))
    if len(final) != 20225 or len({r["sample_id"] for r in final}) != len(final):
        ap.error("final labels are not 20,225 unique sample IDs")
    with args.cell_manifest.open(newline="", encoding="utf-8") as f:
        cells = list(csv.DictReader(f))
    if len(cells) != 196:
        ap.error("expected exactly 196 cells in original source inventory")
    by_cell = {(r["dataset"], r["cell_id"]): r for r in cells}

    index_rows = []
    ok_by_sample = {}
    with args.index.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            index_rows.append(row)
            if row["status"] == "ok":
                sid = row["sample_id"]
                if sid in ok_by_sample:
                    ap.error(f"duplicate extracted sample ID: {sid}")
                ok_by_sample[sid] = row
    selected = defaultdict(set)
    for row in final:
        raw = ok_by_sample.get(row["sample_id"])
        if raw is None:
            ap.error(f"final sample not extracted: {row['sample_id']}")
        if cell_key(raw["cell_id"]) != cell_key(row["matched_cell_id"]):
            ap.error(f"cell ID mismatch: {row['sample_id']}")
        cycle = cycle_number(row["cycle_index"])
        if cycle is None or cycle != cycle_number(raw["cycle_index"]):
            ap.error(f"cycle index mismatch: {row['sample_id']}")
        key = (raw["dataset_name"], raw["cell_id"])
        if key not in by_cell:
            ap.error(f"source cell not in manifest: {key}")
        selected[key].add(cycle)
    if sum(map(len, selected.values())) != 20225:
        ap.error("duplicate cell/cycle pairs in final labels")

    args.audit_dir.mkdir(parents=True)
    args.destination.mkdir(parents=True)
    ledger = []
    missing_cycle_data = []
    for cell in cells:
        key = (cell["dataset"], cell["cell_id"])
        keep = selected.get(key, set())
        for kind, column in (("timeseries", "zenodo_raw_timeseries"), ("cycle_data", "zenodo_raw_cycle_data")):
            member = cell[column]
            src = source_path(args.source_root, member)
            if not src.is_file():
                raise FileNotFoundError(src)
            record = {
                "dataset": key[0], "cell_id": key[1], "file_kind": kind,
                "original_archive_member": member,
                "original_bytes": src.stat().st_size,
                "original_sha256": digest(src),
                "selected_cycles": len(keep),
            }
            if not keep:
                record.update({"action": "omit_whole_file", "curated_bytes": 0, "curated_sha256": ""})
            else:
                dst = source_path(args.destination, member)
                stats = filter_file(src, dst, keep)
                if kind == "timeseries" and stats["missing_selected_cycles"]:
                    raise ValueError(f"Selected cycles absent from {src}: {stats['missing_selected_cycles'][:5]}")
                if kind == "cycle_data" and stats["missing_selected_cycles"]:
                    missing_cycle_data.extend((key[0], key[1], c) for c in stats["missing_selected_cycles"])
                record.update({
                    "action": "filter_to_final_cycles", "curated_bytes": dst.stat().st_size,
                    "curated_sha256": digest(dst), **stats,
                })
            ledger.append(record)

    workbook_src = args.source_root / "dataset_info.xlsx"
    workbook_dst = args.destination / "dataset_info.xlsx"
    wb = load_workbook(workbook_src)
    if wb.sheetnames != ["cells"]:
        raise ValueError(f"Unexpected metadata workbook sheets: {wb.sheetnames}")
    sheet = wb["cells"]
    if str(sheet.cell(1, 1).value).strip() != "Cell ID":
        raise ValueError("Unexpected metadata workbook first column")
    retained_keys = {cell_key(cell) for _, cell in selected}
    removed_metadata = []
    for row in range(sheet.max_row, 1, -1):
        value = sheet.cell(row, 1).value
        if cell_key(value) not in retained_keys:
            removed_metadata.append(str(value))
            sheet.delete_rows(row)
    wb.save(workbook_dst)

    members = {(r["dataset"], r["cell_id"]): r for r in cells}
    deletion_counts = Counter()
    removed_count = kept_count = failed_placeholders = 0
    index_cycles = defaultdict(set)
    with gzip.open(args.audit_dir / "removed_cycles.csv.gz", "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "cell_id", "cycle_index", "reason", "raw_timeseries_member", "raw_cycle_data_member"])
        for row in index_rows:
            cycle = cycle_number(row.get("cycle_index", ""))
            if cycle is None:
                failed_placeholders += 1
                continue
            key = (row["dataset_name"], row["cell_id"])
            index_cycles[key].add(cycle)
            if cycle in selected.get(key, set()):
                kept_count += 1
                continue
            cell = members[key]
            reason = (
                "outside_seven_manuscript_datasets" if cell["category"] == "outside_seven_study_datasets"
                else "cell_without_final_sample" if not selected.get(key)
                else "cycle_not_in_final_20225"
            )
            writer.writerow([key[0], key[1], cycle, reason, cell["zenodo_raw_timeseries"], cell["zenodo_raw_cycle_data"]])
            deletion_counts[reason] += 1
            removed_count += 1
        for cell in cells:
            key = (cell["dataset"], cell["cell_id"])
            source = source_path(args.source_root, cell["zenodo_raw_cycle_data"])
            with source.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
                reader = csv.DictReader(handle)
                cycle_col = next((name for name in reader.fieldnames or [] if name.strip().lower() == "cycle_index"), None)
                if cycle_col is None:
                    raise ValueError(f"Missing Cycle_Index in {source}")
                cycle_data_ids = {cycle_number(row[cycle_col]) for row in reader}
            for cycle in sorted((cycle_data_ids - {None}) - index_cycles[key]):
                if cycle in selected.get(key, set()):
                    raise ValueError(f"Selected cycle lacks waveform index: {key} {cycle}")
                writer.writerow([key[0], key[1], cycle, "cycle_data_without_timeseries", cell["zenodo_raw_timeseries"], cell["zenodo_raw_cycle_data"]])
                deletion_counts["cycle_data_without_timeseries"] += 1
                removed_count += 1

    with (args.audit_dir / "file_actions.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["dataset", "cell_id", "file_kind", "original_archive_member", "action", "selected_cycles",
                  "original_bytes", "original_sha256", "curated_bytes", "curated_sha256", "source_rows",
                  "kept_rows", "removed_rows", "invalid_cycle_index_rows", "kept_cycle_count", "missing_selected_cycles"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(ledger)
    with (args.audit_dir / "metadata_rows_removed.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cell_id"])
        writer.writerows((x,) for x in sorted(removed_metadata))
    with (args.audit_dir / "missing_cycle_data_rows.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "cell_id", "cycle_index"])
        writer.writerows(missing_cycle_data)

    summary = {
        "original_backup": str(args.backup_archive), "original_backup_sha256": backup_hash,
        "source_root": str(args.source_root), "curated_root": str(args.destination),
        "final_labels_sha256": digest(args.final), "fresh_index_sha256": digest(args.index),
        "original_cells": len(cells), "retained_cells": len(selected),
        "original_csv_files": len(ledger), "filtered_csv_files": sum(r["action"] == "filter_to_final_cycles" for r in ledger),
        "omitted_whole_csv_files": sum(r["action"] == "omit_whole_file" for r in ledger),
        "retained_cycle_ids": kept_count, "removed_cycle_ids": removed_count,
        "removed_by_reason": dict(deletion_counts), "failed_index_placeholder_rows": failed_placeholders,
        "metadata_rows_removed": len(removed_metadata), "metadata_rows_retained": sheet.max_row - 1,
        "missing_selected_cycle_data_rows": len(missing_cycle_data),
        "nested_rar_files_omitted": 3, "desktop_metadata_files_omitted": 1,
        "note": "The 20,225-row final labels table defines the retained cycles; the original extraction script does not derive final labels on its own.",
    }
    (args.audit_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if kept_count == 20225 and not missing_cycle_data else 1


if __name__ == "__main__":
    raise SystemExit(main())
