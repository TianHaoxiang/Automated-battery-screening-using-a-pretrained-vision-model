import argparse
import os
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _norm_key(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"[-./\\\s]+", "_", s)
    s = re.sub(r"[^A-Za-z0-9_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s.casefold()


def _extract_base_id(sample_id: str) -> str:
    s = str(sample_id)
    i = s.find("__cyc")
    base = s[:i] if i >= 0 else s
    return base


def _extract_cycle_index(sample_id: str) -> Optional[int]:
    m = re.search(r"__cyc(\d+)", str(sample_id))
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = list(df.columns)
    lower_map = {str(c).strip().casefold(): c for c in cols}

    for cand in candidates:
        if cand.casefold() in lower_map:
            return lower_map[cand.casefold()]

    # fuzzy contains
    for cand in candidates:
        ccf = cand.casefold()
        for c in cols:
            sc = str(c).strip().casefold()
            if ccf in sc:
                return c

    return None


def _build_nominal_capacity_map(meta_xlsx: str) -> Tuple[Dict[str, float], Dict[str, str], List[str]]:
    errors: List[str] = []
    try:
        meta = pd.read_excel(meta_xlsx)
    except Exception as e:
        raise RuntimeError(f"Failed to read metadata xlsx: {meta_xlsx}: {e}")

    cell_col = _find_col(meta, ["Cell ID", "cell_id", "cell id", "CellID", "cell"])
    cap_col = _find_col(meta, ["Ah", "ah", "capacity", "nominal", "标称", "容量", "Ah (标称容量/标况容量)"])

    if cell_col is None:
        raise RuntimeError(f"Cannot find Cell ID column in {meta_xlsx}. Columns={list(meta.columns)}")
    if cap_col is None:
        raise RuntimeError(f"Cannot find nominal capacity (Ah) column in {meta_xlsx}. Columns={list(meta.columns)}")

    meta = meta[[cell_col, cap_col]].copy()
    meta[cell_col] = meta[cell_col].astype(str)
    meta[cap_col] = pd.to_numeric(meta[cap_col], errors="coerce").astype(float)

    cap_map: Dict[str, float] = {}
    key_to_cellid: Dict[str, str] = {}

    for _, row in meta.iterrows():
        cell_id = str(row[cell_col]).strip()
        cap = row[cap_col]
        if not cell_id:
            continue
        if not np.isfinite(cap) or cap <= 0:
            errors.append(f"invalid_nominal_capacity: cell_id={cell_id} cap={cap}")
            continue
        k = _norm_key(cell_id)
        # keep the first occurrence
        cap_map.setdefault(k, float(cap))
        key_to_cellid.setdefault(k, cell_id)

    return cap_map, key_to_cellid, errors


def _robust_dt_seconds(t_s: np.ndarray) -> np.ndarray:
    t = t_s.astype(float)
    dt = np.diff(t, prepend=t[0])
    dt_pos = dt[dt > 0]
    fallback = float(np.median(dt_pos)) if dt_pos.size else 1.0
    dt[0] = 0.0
    dt = np.where(dt > 0, dt, fallback)
    return dt


def _compute_discharge_capacity_ah(curve_csv: str) -> Tuple[Optional[float], List[str]]:
    issues: List[str] = []
    try:
        curve = pd.read_csv(curve_csv)
    except Exception:
        return None, ["curve_csv_read_failed"]

    if curve.empty:
        return None, ["curve_csv_empty"]

    if "phase" not in curve.columns:
        return None, ["curve_csv_missing_phase"]
    if "t_s" not in curve.columns:
        return None, ["curve_csv_missing_t_s"]

    # Prefer discharge phase rows
    df = curve.loc[curve["phase"].astype(str) == "discharge"].copy()
    if df.empty:
        return None, ["missing_discharge_phase"]

    # Use capacity column if present
    cap_col = _find_col(df, [
        "discharge_capacity_ah",
        "Discharge_Capacity (Ah)",
        "discharge_capacity",
        "capacity_ah",
        "Capacity (Ah)",
    ])
    if cap_col is not None:
        cap = pd.to_numeric(df[cap_col], errors="coerce").astype(float)
        cap = cap[np.isfinite(cap)]
        if len(cap):
            return float(np.max(cap) - np.min(cap)), issues

    # Otherwise integrate |I| over time
    cur_col = "current_A" if "current_A" in df.columns else ("current_abs_A" if "current_abs_A" in df.columns else None)
    if cur_col is None:
        return None, ["curve_csv_missing_current"]

    df["t_s"] = pd.to_numeric(df["t_s"], errors="coerce").astype(float)
    df[cur_col] = pd.to_numeric(df[cur_col], errors="coerce").astype(float)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["t_s", cur_col])
    if df.empty:
        return None, ["discharge_no_valid_points"]

    df = df.sort_values("t_s")
    t = df["t_s"].to_numpy(dtype=float)
    i = np.abs(df[cur_col].to_numpy(dtype=float))

    dt = _robust_dt_seconds(t)
    cap_ah = float(np.sum(i * dt) / 3600.0)

    if not np.isfinite(cap_ah) or cap_ah <= 0:
        return None, ["discharge_capacity_invalid"]

    return cap_ah, issues


def _assign_class(soh: float) -> str:
    if soh < 0.8:
        return "A"
    if soh < 0.9:
        return "B"
    return "C"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--report_xlsx",
        type=str,
        default=r"F:\\Battery\\dataset\\Tao\\Battery_Archive\\outputs\\checked_charge_discharge_report.xlsx",
    )
    ap.add_argument(
        "--meta_xlsx",
        type=str,
        default=r"F:\\Battery\\dataset\\Tao\\Battery_Archive\\outputs\\dataset_info.xlsx",
        help="Cell metadata containing Cell ID and nominal capacity (Ah)",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=r"F:\\Battery\\dataset\\Tao\\Battery_Archive\\outputs",
        help="Output directory (Classified_Samples and reports)",
    )
    ap.add_argument(
        "--copy",
        dest="copy",
        action="store_true",
        default=True,
        help="Copy sample folders into Classified_Samples (default: enabled)",
    )
    ap.add_argument(
        "--no_copy",
        dest="copy",
        action="store_false",
        help="Do not copy sample folders (only write reports)",
    )
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting existing destination folders")
    ap.add_argument("--limit", type=int, default=0, help="For debugging: only process first N rows (0=all)")

    args = ap.parse_args()

    report_xlsx = os.path.abspath(args.report_xlsx)
    meta_xlsx = os.path.abspath(args.meta_xlsx)
    out_dir = os.path.abspath(args.out_dir)

    if not os.path.exists(report_xlsx):
        raise SystemExit(f"Missing report file: {report_xlsx}")

    if not os.path.exists(meta_xlsx):
        # User may refer to it as dataset_into.xlsx
        alt = os.path.join(os.path.dirname(meta_xlsx), "dataset_into.xlsx")
        if os.path.exists(alt):
            meta_xlsx = alt
        else:
            raise SystemExit(f"Missing metadata file: {meta_xlsx}")

    os.makedirs(out_dir, exist_ok=True)

    print(f"Using metadata file: {meta_xlsx}")

    cap_map, key_to_cellid, meta_errors = _build_nominal_capacity_map(meta_xlsx)

    try:
        rep = pd.read_excel(report_xlsx)
    except Exception as e:
        raise SystemExit(f"Failed to read report xlsx: {report_xlsx}: {e}")

    sid_col = _find_col(rep, ["sample_id", "sample id"]) or "sample_id"
    sdir_col = _find_col(rep, ["sample_dir", "sample dir", "path", "dir"]) or "sample_dir"

    if sid_col not in rep.columns or sdir_col not in rep.columns:
        raise SystemExit(f"Report must contain sample_id and sample_dir. Columns={list(rep.columns)}")

    rep = rep[[sid_col, sdir_col]].copy()
    rep = rep.dropna(subset=[sid_col, sdir_col])

    if args.limit and args.limit > 0:
        rep = rep.head(int(args.limit)).copy()

    try:
        from tqdm import tqdm  # type: ignore

        iterator = tqdm(rep.itertuples(index=False), total=len(rep))
    except Exception:
        iterator = rep.itertuples(index=False)

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    class_counts = {"A": 0, "B": 0, "C": 0}

    classified_root = os.path.join(out_dir, "Classified_Samples")
    if args.copy:
        for c in ["A", "B", "C"]:
            os.makedirs(os.path.join(classified_root, c), exist_ok=True)

    for row in iterator:
        sample_id = str(getattr(row, sid_col))
        sample_dir = str(getattr(row, sdir_col))

        cyc = _extract_cycle_index(sample_id)

        base_id = _extract_base_id(sample_id)
        base_key = _norm_key(base_id)

        nominal = cap_map.get(base_key)
        matched_cell_id = key_to_cellid.get(base_key)

        curve_csv = os.path.join(sample_dir, "curve.csv")

        if not os.path.exists(sample_dir):
            errors.append(
                {
                    "sample_id": sample_id,
                    "cycle_index": cyc,
                    "original_path": sample_dir,
                    "error": "sample_dir_not_found",
                }
            )
            continue

        if nominal is None:
            errors.append(
                {
                    "sample_id": sample_id,
                    "cycle_index": cyc,
                    "original_path": sample_dir,
                    "error": "nominal_capacity_not_found",
                    "base_id": base_id,
                }
            )
            continue

        if not os.path.exists(curve_csv):
            errors.append(
                {
                    "sample_id": sample_id,
                    "cycle_index": cyc,
                    "original_path": sample_dir,
                    "matched_cell_id": matched_cell_id,
                    "nominal_capacity": nominal,
                    "error": "missing_curve_csv",
                }
            )
            continue

        measured, cap_issues = _compute_discharge_capacity_ah(curve_csv)
        if measured is None:
            errors.append(
                {
                    "sample_id": sample_id,
                    "cycle_index": cyc,
                    "original_path": sample_dir,
                    "matched_cell_id": matched_cell_id,
                    "nominal_capacity": nominal,
                    "error": ";".join(cap_issues) if cap_issues else "measured_capacity_failed",
                }
            )
            continue

        soh = float(measured) / float(nominal)
        if not np.isfinite(soh):
            errors.append(
                {
                    "sample_id": sample_id,
                    "cycle_index": cyc,
                    "original_path": sample_dir,
                    "matched_cell_id": matched_cell_id,
                    "nominal_capacity": nominal,
                    "measured_capacity": measured,
                    "error": "soh_invalid",
                }
            )
            continue

        cls = _assign_class(soh)
        class_counts[cls] += 1

        dest_dir = os.path.join(classified_root, cls, os.path.basename(sample_dir.rstrip("\\/")))

        copy_status = "not_copied"
        if args.copy:
            try:
                if os.path.exists(dest_dir):
                    if args.overwrite:
                        shutil.rmtree(dest_dir)
                    else:
                        copy_status = "exists_skipped"
                if copy_status != "exists_skipped":
                    shutil.copytree(sample_dir, dest_dir)
                    copy_status = "copied"
            except Exception as e:
                copy_status = f"copy_failed:{e}"

        results.append(
            {
                "sample_id": sample_id,
                "cycle_index": cyc,
                "original_path": sample_dir,
                "matched_cell_id": matched_cell_id,
                "nominal_capacity": float(nominal),
                "measured_capacity": float(measured),
                "soh": float(soh),
                "assigned_class": cls,
                "copy_status": copy_status,
                "issues": ";".join(cap_issues) if cap_issues else "",
            }
        )

    out_results = os.path.join(out_dir, "soh_classification_results.csv")
    out_errors = os.path.join(out_dir, "soh_classification_errors.csv")

    pd.DataFrame(results).to_csv(out_results, index=False)
    pd.DataFrame(errors).to_csv(out_errors, index=False)

    # Summary
    print("=== SOH Classification Summary ===")
    print(f"report: {report_xlsx}")
    print(f"meta:   {meta_xlsx}")
    print(f"out:    {out_dir}")
    print(f"results_rows: {len(results)}")
    print(f"errors_rows:  {len(errors)}")
    print("class_counts:")
    for k in ["A", "B", "C"]:
        print(f"  {k}: {class_counts[k]}")
    if meta_errors:
        print(f"metadata_warnings: {len(meta_errors)}")

    print(f"results_csv: {out_results}")
    print(f"errors_csv:  {out_errors}")
    if args.copy:
        print(f"classified_root: {classified_root}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
