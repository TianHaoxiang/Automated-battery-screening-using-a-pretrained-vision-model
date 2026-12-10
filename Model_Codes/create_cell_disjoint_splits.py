"""Create reproducible, cell-disjoint five-fold indices for the ordered labels CSV.

This changes only the experimental partition. It does not change sample selection,
SOH labels, AMOTF construction, or the classifier.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


def _allocation(counts: np.ndarray, targets: np.ndarray, n_splits: int, time_limit: float) -> np.ndarray:
    """Assign every group once, minimizing absolute row and stratum deviations."""
    n_groups, n_features = counts.shape
    targets = np.asarray(targets, dtype=float).reshape(n_splits, n_features)
    n_binary = n_groups * n_splits
    n_deviation = n_splits * n_features
    n_variables = n_binary + n_deviation
    objective = np.zeros(n_variables)
    # The first feature is the total row count; classes and datasets follow.
    emphasis = np.array([10.0] + [1.0] * (n_features - 1))
    objective[n_binary:] = (emphasis / np.maximum(targets, 1.0)).ravel()
    constraints = lil_matrix((n_groups + 2 * n_deviation, n_variables), dtype=float)
    lower = np.full(constraints.shape[0], -np.inf)
    upper = np.zeros(constraints.shape[0])
    for group in range(n_groups):
        for fold in range(n_splits):
            constraints[group, fold * n_groups + group] = 1.0
        lower[group] = upper[group] = 1.0
    for fold in range(n_splits):
        for feature in range(n_features):
            slot = fold * n_features + feature
            deviation_col = n_binary + slot
            row_pos = n_groups + 2 * slot
            row_neg = row_pos + 1
            for group in range(n_groups):
                value = float(counts[group, feature])
                if value:
                    constraints[row_pos, fold * n_groups + group] = value
                    constraints[row_neg, fold * n_groups + group] = -value
            constraints[row_pos, deviation_col] = -1.0
            constraints[row_neg, deviation_col] = -1.0
            upper[row_pos] = targets[fold, feature]
            upper[row_neg] = -targets[fold, feature]
    bounds = Bounds(np.zeros(n_variables), np.r_[np.ones(n_binary), np.full(n_deviation, np.inf)])
    integrality = np.r_[np.ones(n_binary, dtype=int), np.zeros(n_deviation, dtype=int)]
    result = milp(
        objective,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(constraints.tocsr(), lower, upper),
        options={"time_limit": time_limit, "mip_rel_gap": 0.02},
    )
    if result.x is None:
        raise RuntimeError(f"Could not allocate cell groups: {result.message}")
    assignment = result.x[:n_binary].reshape(n_splits, n_groups).argmax(axis=0)
    if not np.allclose(result.x[:n_binary].reshape(n_splits, n_groups).sum(axis=0), 1):
        raise RuntimeError("Invalid group allocation")
    return assignment


def _select_validation(counts: np.ndarray, eligible: np.ndarray, target: np.ndarray, time_limit: float) -> np.ndarray:
    """Pick whole cells from the training pool with about 10% of all cycles."""
    allowed = np.flatnonzero(eligible)
    selected = _allocation(counts[allowed], np.vstack([target, counts[allowed].sum(axis=0) - target]), 2, time_limit)
    validation = np.zeros(len(counts), dtype=bool)
    validation[allowed[selected == 0]] = True
    return validation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels_csv", type=Path, default=Path("data/soh_classification_results_portable.csv"))
    parser.add_argument("--out_dir", type=Path, default=Path("data/cell_disjoint_5fold"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--time_limit", type=float, default=30.0)
    args = parser.parse_args()
    if args.folds != 5:
        parser.error("This release records the manuscript's five-fold protocol")
    raw = args.labels_csv.read_bytes()
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    if not rows or any(not row.get("matched_cell_id", "").strip() for row in rows):
        parser.error("Every labels row needs a matched_cell_id")
    if len({row["sample_id"] for row in rows}) != len(rows):
        parser.error("sample_id values must be unique")
    labels = [row["assigned_class"] for row in rows]
    if set(labels) != {"A", "B", "C"}:
        parser.error("Expected the manuscript's A, B, C classes")
    cell_to_rows: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        cell_to_rows[row["matched_cell_id"]].append(index)
    cells = sorted(cell_to_rows)
    datasets = sorted({row["sample_id"].split("_", 1)[0] for row in rows})
    feature_names = ["total"] + [f"class_{name}" for name in "ABC"] + [f"dataset_{name}" for name in datasets]
    counts = np.zeros((len(cells), len(feature_names)), dtype=int)
    for cell_index, cell in enumerate(cells):
        for index in cell_to_rows[cell]:
            row = rows[index]
            counts[cell_index, 0] += 1
            counts[cell_index, 1 + "ABC".index(row["assigned_class"])] += 1
            counts[cell_index, 4 + datasets.index(row["sample_id"].split("_", 1)[0])] += 1
    total = counts.sum(axis=0).astype(float)
    test_assignment = _allocation(counts, np.tile(total / args.folds, (args.folds, 1)), args.folds, args.time_limit)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "labels_csv": str(args.labels_csv),
        "labels_sha256": hashlib.sha256(raw).hexdigest(),
        "n_rows": len(rows),
        "n_cells": len(cells),
        "method": "mixed-integer cell-group allocation; each cell tested once across five folds",
        "target_row_ratio_train_val_test": [0.7, 0.1, 0.2],
        "folds": [],
    }
    all_test = []
    for fold in range(args.folds):
        test_cells = test_assignment == fold
        val_cells = _select_validation(counts, ~test_cells, total * 0.1, args.time_limit)
        train_cells = ~(test_cells | val_cells)
        cell_sets = [set(np.array(cells)[mask]) for mask in (train_cells, val_cells, test_cells)]
        if any(cell_sets[i] & cell_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise RuntimeError(f"Cell overlap in fold {fold}")
        indices = {}
        for name, cell_set in zip(("train", "val", "test"), cell_sets):
            indices[f"{name}_idx"] = [i for i, row in enumerate(rows) if row["matched_cell_id"] in cell_set]
        union = indices["train_idx"] + indices["val_idx"] + indices["test_idx"]
        if len(union) != len(rows) or len(set(union)) != len(rows):
            raise RuntimeError(f"Row coverage error in fold {fold}")
        if any(not set(labels[i] for i in indices[f"{name}_idx"]) == {"A", "B", "C"} for name in ("train", "val", "test")):
            raise RuntimeError(f"A class is absent from fold {fold}")
        folder = args.out_dir / f"fold_{fold}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "split_indices.json").write_text(json.dumps(indices, separators=(",", ":")) + "\n")
        all_test.extend(indices["test_idx"])
        summary = {"fold": fold, "n_rows": {name: len(indices[f"{name}_idx"]) for name in ("train", "val", "test")},
                   "n_cells": {name: len(cell_set) for name, cell_set in zip(("train", "val", "test"), cell_sets)},
                   "class_counts": {name: dict(Counter(labels[i] for i in indices[f"{name}_idx"])) for name in ("train", "val", "test")},
                   "cell_overlap": 0}
        report["folds"].append(summary)
    if sorted(all_test) != list(range(len(rows))):
        raise RuntimeError("Every cycle must appear in exactly one test fold")
    (args.out_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
