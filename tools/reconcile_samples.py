#!/usr/bin/env python3
"""Compare a fresh extraction index with the final and intermediate label tables.

This audits identities and recorded labels. Extraction does not calculate SOH or
assign classes, so label comparisons use the separate intermediate SOH table.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cell_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--final", required=True, type=Path)
    parser.add_argument("--intermediate", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--require-exact-final", action="store_true", help="Require only the final 20,225 cycles and labels, with no extra or skipped rows")
    args = parser.parse_args()

    index = pd.read_csv(args.index, low_memory=False)
    final = pd.read_csv(args.final, low_memory=False)
    intermediate = pd.read_csv(args.intermediate, low_memory=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ok = index.loc[index["status"].eq("ok")].copy()
    final["sample_id"] = final["sample_id"].astype(str)
    intermediate["sample_id"] = intermediate["sample_id"].astype(str)
    ok["sample_id"] = ok["sample_id"].astype(str)
    duplicate_counts = {
        "extracted_ok_sample_ids": int(ok["sample_id"].duplicated().sum()),
        "final_sample_ids": int(final["sample_id"].duplicated().sum()),
        "intermediate_sample_ids": int(intermediate["sample_id"].duplicated().sum()),
    }
    final["cell_cycle_key"] = [
        _cell_key(cell) + ":" + str(int(cycle))
        for cell, cycle in zip(final["matched_cell_id"], final["cycle_index"])
    ]
    duplicate_counts["final_cell_cycle_pairs"] = int(final["cell_cycle_key"].duplicated().sum())

    ok_one = ok.drop_duplicates("sample_id").set_index("sample_id")
    mid_one = intermediate.drop_duplicates("sample_id").set_index("sample_id")
    final_ids = set(final["sample_id"])
    mid_ids = set(intermediate["sample_id"])

    compared = final.copy()
    compared["extracted_status"] = np.where(compared["sample_id"].isin(ok_one.index), "ok", "missing")
    compared["raw_cell_id"] = compared["sample_id"].map(ok_one["cell_id"])
    compared["raw_cycle_index"] = compared["sample_id"].map(ok_one["cycle_index"])
    compared["raw_dataset"] = compared["sample_id"].map(ok_one["dataset_name_safe"])
    compared["source_nominal_capacity_Ah"] = compared["sample_id"].map(ok_one["nominal_capacity_Ah"])
    compared["intermediate_soh"] = compared["sample_id"].map(mid_one["soh"])
    compared["intermediate_class"] = compared["sample_id"].map(mid_one["assigned_class"])
    compared["intermediate_measured_capacity"] = compared["sample_id"].map(mid_one["measured_capacity"])
    compared["cell_id_match"] = [
        bool(pd.notna(raw)) and _cell_key(raw) == _cell_key(label)
        for raw, label in zip(compared["raw_cell_id"], compared["matched_cell_id"])
    ]
    compared["cycle_index_match"] = compared["cycle_index"].eq(compared["raw_cycle_index"])
    compared["dataset_match"] = [
        bool(pd.notna(raw)) and str(raw) == re.search(r"(?:^|/)features/([^/]+)/", str(path).replace("\\", "/")).group(1)
        if re.search(r"(?:^|/)features/([^/]+)/", str(path).replace("\\", "/")) else False
        for raw, path in zip(compared["raw_dataset"], compared["original_path"])
    ]
    compared["nominal_capacity_match"] = np.isclose(
        compared["nominal_capacity"], compared["source_nominal_capacity_Ah"], rtol=0, atol=1e-12, equal_nan=False
    )
    compared["soh_matches_intermediate"] = np.isclose(
        compared["soh"], compared["intermediate_soh"], rtol=0, atol=1e-12, equal_nan=False
    )
    compared["capacity_matches_intermediate"] = np.isclose(
        compared["measured_capacity"], compared["intermediate_measured_capacity"], rtol=0, atol=1e-12, equal_nan=False
    )
    compared["class_matches_intermediate"] = compared["assigned_class"].eq(compared["intermediate_class"])
    compared["soh_ratio_match"] = np.isclose(
        compared["soh"], compared["measured_capacity"] / compared["nominal_capacity"], rtol=0, atol=1e-12, equal_nan=False
    )
    expected_class = np.where(compared["soh"] <= 0.8, "A", np.where(compared["soh"] <= 0.9, "B", "C"))
    compared["class_boundary_match"] = compared["assigned_class"].eq(expected_class)
    compared.to_csv(args.out_dir / "final_row_comparison.csv", index=False)

    extra = ok.loc[~ok["sample_id"].isin(final_ids)].copy()
    extra["in_intermediate_labels"] = extra["sample_id"].isin(mid_ids)
    extra[["dataset_name", "cell_id", "cycle_index", "sample_id", "in_intermediate_labels"]].to_csv(
        args.out_dir / "extracted_not_in_final.csv", index=False
    )
    intermediate.loc[~intermediate["sample_id"].isin(final_ids)].to_csv(
        args.out_dir / "intermediate_not_in_final.csv", index=False
    )

    checks = [
        "cell_id_match", "cycle_index_match", "dataset_match", "nominal_capacity_match",
        "soh_matches_intermediate", "capacity_matches_intermediate", "class_matches_intermediate",
        "soh_ratio_match", "class_boundary_match",
    ]
    mismatch_counts = {name: int((~compared[name]).sum()) for name in checks}
    summary = {
        "input_sha256": {str(path): _sha256(path) for path in (args.index, args.final, args.intermediate)},
        "source_index_rows": int(len(index)),
        "source_status_counts": {str(k): int(v) for k, v in index["status"].value_counts(dropna=False).items()},
        "source_ok_rows": int(len(ok)),
        "intermediate_rows": int(len(intermediate)),
        "final_rows": int(len(final)),
        "final_missing_from_extracted_ok": int(compared["extracted_status"].eq("missing").sum()),
        "final_missing_from_intermediate": int((~compared["sample_id"].isin(mid_ids)).sum()),
        "extracted_ok_not_in_final": int(len(extra)),
        "intermediate_not_in_final": int((~intermediate["sample_id"].isin(final_ids)).sum()),
        "duplicates": duplicate_counts,
        "mismatches": mismatch_counts,
        "identity_and_label_comparison_pass": (
            len(final) == 20225
            and not any(duplicate_counts.values())
            and not any(mismatch_counts.values())
            and not compared["extracted_status"].eq("missing").any()
        ),
        "label_provenance_limit": "Extractor does not independently calculate SOH or assigned_class; these were checked against the separate intermediate table and the published class boundaries.",
    }
    if args.require_exact_final:
        summary["exact_final_reproduction_pass"] = (
            summary["identity_and_label_comparison_pass"]
            and len(index) == len(final)
            and len(ok) == len(final)
            and len(intermediate) == len(final)
            and len(extra) == 0
            and summary["intermediate_not_in_final"] == 0
        )
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    passed = summary.get("exact_final_reproduction_pass", summary["identity_and_label_comparison_pass"])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
