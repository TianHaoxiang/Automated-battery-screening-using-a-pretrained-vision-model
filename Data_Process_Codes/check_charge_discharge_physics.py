import argparse
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _safe_read_png(path: str) -> bool:
    try:
        if not os.path.exists(path):
            return False
        if os.path.getsize(path) <= 0:
            return False

        # Fast signature check
        with open(path, "rb") as f:
            sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            return False

        # If Pillow is available, do a deeper verify.
        try:
            from PIL import Image

            with Image.open(path) as im:
                im.verify()
        except Exception:
            # If Pillow is not installed or verify fails, still treat signature-valid PNG as readable.
            pass

        return True
    except Exception:
        return False


def _monotonicity_score(y: np.ndarray, direction: str) -> float:
    """Return fraction of steps consistent with monotone trend.

    direction:
      - 'inc': expect non-decreasing
      - 'dec': expect non-increasing
    """
    if y.size < 3:
        return 1.0
    dy = np.diff(y)
    eps = 1e-12
    if direction == "inc":
        good = dy >= -eps
    elif direction == "dec":
        good = dy <= eps
    else:
        raise ValueError(direction)
    return float(np.mean(good))


def _largest_rebound(y: np.ndarray, direction: str) -> float:
    """Largest opposite-direction jump (absolute, in same units as y)."""
    if y.size < 3:
        return 0.0
    dy = np.diff(y)
    if direction == "inc":
        # rebound means a negative jump
        return float(np.max(np.maximum(0.0, -dy)))
    if direction == "dec":
        # rebound means a positive jump
        return float(np.max(np.maximum(0.0, dy)))
    raise ValueError(direction)


def _normalize(y: np.ndarray) -> np.ndarray:
    y = y.astype(float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return y
    ymin = float(np.min(y))
    ymax = float(np.max(y))
    rng = ymax - ymin
    if not np.isfinite(rng) or rng <= 0:
        return np.zeros_like(y)
    return (y - ymin) / rng


def _phase_df(curve: pd.DataFrame, phase: str) -> pd.DataFrame:
    df = curve.loc[curve.get("phase", "") == phase].copy()
    if df.empty:
        return df
    # Prefer SOC ordering if present; otherwise time
    if "soc_pct" in df.columns:
        return df.sort_values("soc_pct") if phase == "charge" else df.sort_values("soc_pct", ascending=False)
    if "t_s" in df.columns:
        return df.sort_values("t_s")
    return df


def _compute_basic_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if df.empty:
        return out

    v = pd.to_numeric(df.get("voltage_V"), errors="coerce").astype(float).to_numpy()
    i = pd.to_numeric(df.get("current_A"), errors="coerce").astype(float).to_numpy() if "current_A" in df.columns else None

    v = v[np.isfinite(v)]
    out["n_points"] = int(len(v))
    if len(v) > 0:
        out["v_min"] = float(np.min(v))
        out["v_max"] = float(np.max(v))
        out["v_range"] = float(np.max(v) - np.min(v))
    if i is not None:
        i2 = i[np.isfinite(i)]
        if len(i2) > 0:
            out["i_median"] = float(np.median(np.abs(i2)))
            out["i_max"] = float(np.max(np.abs(i2)))

    return out


def check_charge_curve(df_charge: pd.DataFrame) -> Tuple[bool, List[str], Dict[str, Any]]:
    issues: List[str] = []
    m = _compute_basic_metrics(df_charge)

    if df_charge.empty:
        return False, ["missing_charge_phase"], m

    v = pd.to_numeric(df_charge["voltage_V"], errors="coerce").astype(float).to_numpy()
    v = v[np.isfinite(v)]
    if v.size < 30:
        issues.append("charge_too_few_points")

    v_rng = float(np.max(v) - np.min(v)) if v.size else 0.0
    m["v_rng"] = v_rng

    # Monotonic increase (allow a few small dips)
    mono = _monotonicity_score(v, "inc")
    m["mono_inc_frac"] = mono
    if mono < 0.92:
        issues.append("charge_voltage_not_monotonic")

    # Large voltage dip relative to range
    rebound = _largest_rebound(v, "inc")
    m["max_dip_V"] = rebound
    if v_rng > 0 and rebound / v_rng > 0.12:
        issues.append("charge_voltage_large_dip")

    # Smoothness: gradient variance (normalized)
    vn = _normalize(v)
    if vn.size >= 5:
        gv = np.diff(vn)
        m["grad_var"] = float(np.var(gv))
        if float(np.var(gv)) > 0.015:
            issues.append("charge_voltage_jagged")

    # CCCV shape heuristic: early slope higher than late slope
    if vn.size >= 40:
        n = vn.size
        early = vn[: int(0.4 * n)]
        late = vn[int(0.7 * n) :]
        if early.size >= 5 and late.size >= 5:
            s_early = float(np.median(np.diff(early)))
            s_late = float(np.median(np.diff(late)))
            m["slope_early"] = s_early
            m["slope_late"] = s_late
            # Expect late slope smaller (CV plateau) but allow weak CCCV
            if s_late > 0.85 * s_early and s_early > 1e-4:
                issues.append("charge_cccv_not_obvious")

    return len(issues) == 0, issues, m


def check_discharge_curve(df_discharge: pd.DataFrame) -> Tuple[bool, List[str], Dict[str, Any]]:
    issues: List[str] = []
    m = _compute_basic_metrics(df_discharge)

    if df_discharge.empty:
        return False, ["missing_discharge_phase"], m

    v = pd.to_numeric(df_discharge["voltage_V"], errors="coerce").astype(float).to_numpy()
    v = v[np.isfinite(v)]
    if v.size < 30:
        issues.append("discharge_too_few_points")

    v_rng = float(np.max(v) - np.min(v)) if v.size else 0.0
    m["v_rng"] = v_rng

    # Monotonic decrease
    mono = _monotonicity_score(v, "dec")
    m["mono_dec_frac"] = mono
    if mono < 0.92:
        issues.append("discharge_voltage_not_monotonic")

    rebound = _largest_rebound(v, "dec")
    m["max_rebound_V"] = rebound
    if v_rng > 0 and rebound / v_rng > 0.12:
        issues.append("discharge_has_voltage_rebound")

    vn = _normalize(v)
    if vn.size >= 5:
        gv = np.diff(vn)
        m["grad_var"] = float(np.var(gv))
        if float(np.var(gv)) > 0.02:
            issues.append("discharge_voltage_jagged")

    # Reject charge-like overall structure: if voltage increases net from start to end
    if v.size >= 2:
        net = float(v[-1] - v[0])
        m["net_delta_V"] = net
        if net > 0:
            issues.append("discharge_overall_increasing")

    return len(issues) == 0, issues, m


def analyze_sample_dir(sample_dir: str) -> Optional[Dict[str, Any]]:
    curve_path = os.path.join(sample_dir, "curve.csv")
    charge_png = os.path.join(sample_dir, "charge.png")
    discharge_png = os.path.join(sample_dir, "discharge.png")

    has_curve = os.path.exists(curve_path)
    has_charge_png = os.path.exists(charge_png)
    has_discharge_png = os.path.exists(discharge_png)

    if not (has_curve or has_charge_png or has_discharge_png):
        return None

    png_charge_ok = _safe_read_png(charge_png) if has_charge_png else False
    png_discharge_ok = _safe_read_png(discharge_png) if has_discharge_png else False

    issues: List[str] = []
    charge_pass = False
    discharge_pass = False
    charge_metrics: Dict[str, Any] = {}
    discharge_metrics: Dict[str, Any] = {}

    if not has_curve:
        issues.append("missing_curve_csv")
    else:
        try:
            curve = pd.read_csv(curve_path)
        except Exception:
            curve = None
            issues.append("curve_csv_read_failed")

        if curve is not None and ("phase" in curve.columns) and ("voltage_V" in curve.columns):
            df_charge = _phase_df(curve, "charge")
            df_discharge = _phase_df(curve, "discharge")

            charge_pass, charge_issues, charge_metrics = check_charge_curve(df_charge)
            discharge_pass, discharge_issues, discharge_metrics = check_discharge_curve(df_discharge)
            issues.extend(charge_issues)
            issues.extend(discharge_issues)
        else:
            issues.append("curve_csv_missing_required_columns")

    if has_charge_png and (not png_charge_ok):
        issues.append("charge_png_corrupt")
    if has_discharge_png and (not png_discharge_ok):
        issues.append("discharge_png_corrupt")

    # sample_id heuristic: last path component
    sample_id = os.path.basename(sample_dir.rstrip("\\/"))

    return {
        "sample_id": sample_id,
        "sample_dir": sample_dir,
        "has_curve_csv": has_curve,
        "has_charge_png": has_charge_png,
        "has_discharge_png": has_discharge_png,
        "charge_pass": bool(charge_pass),
        "discharge_pass": bool(discharge_pass),
        "pass": bool(charge_pass and discharge_pass),
        "issues": ";".join(sorted(set(issues))) if issues else "",
        "charge_metrics": charge_metrics,
        "discharge_metrics": discharge_metrics,
    }


def iter_sample_dirs(root: str, include_curve_only: bool = False) -> List[str]:
    out: List[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        files = set(filenames)
        # Only treat directories containing charge/discharge PNG as sample dirs.
        if ("charge.png" in files) or ("discharge.png" in files) or (include_curve_only and "curve.csv" in files):
            out.append(dirpath)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=str,
        default=r"F:\\Battery\\dataset\\Tao\\Battery_Archive\\outputs\\features",
        help="Root directory to scan",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=r"F:\\Battery\\dataset\\Tao\\Battery_Archive\\outputs",
        help="Output directory for reports",
    )
    ap.add_argument("--export_csv", action="store_true", help="Also export CSV reports")
    ap.add_argument("--include_curve_only", action="store_true", help="Audit extraction without PNG rendering; curve quality rules are unchanged")

    args = ap.parse_args()

    root = os.path.abspath(args.root)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    sample_dirs = iter_sample_dirs(root, include_curve_only=bool(args.include_curve_only))
    rows: List[Dict[str, Any]] = []

    for sd in sample_dirs:
        r = analyze_sample_dir(sd)
        if r is None:
            continue

        # Flatten a few key metrics into columns (keep report readable)
        flat: Dict[str, Any] = {
            "sample_id": r["sample_id"],
            "sample_dir": r["sample_dir"],
            "has_curve_csv": r["has_curve_csv"],
            "has_charge_png": r["has_charge_png"],
            "has_discharge_png": r["has_discharge_png"],
            "charge_pass": r["charge_pass"],
            "discharge_pass": r["discharge_pass"],
            "pass": r["pass"],
            "issues": r["issues"],
        }

        cm = r.get("charge_metrics") or {}
        dm = r.get("discharge_metrics") or {}

        for k in ["n_points", "v_min", "v_max", "v_range", "mono_inc_frac", "max_dip_V", "grad_var", "slope_early", "slope_late"]:
            if k in cm:
                flat[f"charge_{k}"] = cm[k]
        for k in ["n_points", "v_min", "v_max", "v_range", "mono_dec_frac", "max_rebound_V", "grad_var", "net_delta_V"]:
            if k in dm:
                flat[f"discharge_{k}"] = dm[k]

        rows.append(flat)

    df = pd.DataFrame(rows)
    if df.empty:
        print(f"No samples found under: {root}")
        return 2

    report_xlsx = os.path.join(out_dir, "check_charge_discharge_report.xlsx")
    checked_xlsx = os.path.join(out_dir, "checked_charge_discharge_report.xlsx")

    with pd.ExcelWriter(report_xlsx, engine="openpyxl") as w:
        df.to_excel(w, index=False, sheet_name="report")

    df_ok = df.loc[df["pass"] == True].copy()
    with pd.ExcelWriter(checked_xlsx, engine="openpyxl") as w:
        df_ok[["sample_id", "sample_dir"]].to_excel(w, index=False, sheet_name="checked")

    if args.export_csv:
        df.to_csv(os.path.join(out_dir, "check_charge_discharge_report.csv"), index=False)
        df_ok[["sample_id", "sample_dir"]].to_csv(os.path.join(out_dir, "checked_charge_discharge_report.csv"), index=False)

    # Console summary
    n_total = int(len(df))
    n_ok = int(df["pass"].sum())
    print("=== Charge/Discharge Physics Check Summary ===")
    print(f"root: {root}")
    print(f"samples: {n_total}")
    print(f"pass: {n_ok}")
    print(f"fail: {n_total - n_ok}")
    print(f"report: {report_xlsx}")
    print(f"checked: {checked_xlsx}")

    # Top issues
    issues_series = df.loc[df["pass"] == False, "issues"].fillna("")
    counts: Dict[str, int] = {}
    for s in issues_series:
        for it in str(s).split(";"):
            it = it.strip()
            if not it:
                continue
            counts[it] = counts.get(it, 0) + 1
    if counts:
        top = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:20]
        print("\nTop issues:")
        for k, v in top:
            print(f"- {k}: {v}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
