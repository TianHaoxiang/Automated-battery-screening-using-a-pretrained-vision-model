# Automated screening of large-scale retired batteries without manual labeling via a pretrained vision model beyond the battery domain

Code and data workflow for the [accepted manuscript](#8-citation) in *Energy & Environmental Science* (9 December 2026). Article DOI and final bibliographic details are pending.

## 1. Project Overview

One qualified charge–discharge cycle is one screening sample. The workflow screens cycle quality, aligns charge and discharge by relative state of charge (SOC), constructs an **amplitude-aware multi-span ordinal transition field (AMOTF)** for each phase, and classifies capacity-based state of health (SOH) using a **DINOv3 ConvNeXt-Tiny** backbone and concatenated phase features. Training uses SOH labels; deployment needs no additional manual labeling of battery history.

The final cohort has **20,225 cycle-level records from 121 cells** across seven datasets. Classes are **A: SOH ≤ 0.8**, **B: 0.8 < SOH ≤ 0.9**, and **C: SOH > 0.9**. A cycle is the prediction unit; a cell is the grouping unit for cell-disjoint evaluation.

## 2. Repository Structure

```text
.
├── Data_Process_Codes/       source extraction and screening
├── Model_Codes/              AMOTF construction and model training
├── data/                     ordered labels and cell-disjoint splits
├── tools/                    data and split checks
├── tests/                    AMOTF checks
├── run_battery_soh_dino.py   root command dispatcher
└── run_cell_disjoint_*.sh    50-epoch training launchers
```

Generated files stay outside GitHub: `Data/Raw_Data/`, `Data/Data_Process_Output/`, and `Data/Model_Output/` under the working-data root. No empty output folders are tracked.

## 3. Folder-Level Description

| Path | Role |
| --- | --- |
| `Data_Process_Codes/` | Extract complete cycles, screen physical curves, and assign SOH classes. |
| `Model_Codes/` | Build charge/discharge AMOTF tensors and train the classifier. |
| `data/` | Preserve the ordered 20,225-row labels and five cell-disjoint splits. |
| `tools/` | Check release inputs, splits, and sample reconciliation. |

Historical filenames remain for compatibility; **AMOTF** is the manuscript term.

## 4. Data Availability and Placement

- [Original Zenodo archive](https://zenodo.org/records/20054162): unfiltered source data and historical release materials.
- Curated Zenodo record `25044480` is prepared but not yet public. Its cycle-filtered `Raw_Data.tar.gz` and split `Data_Process_Output.tar.gz.part-*` archive will accompany that record.
- Place source files at `<working-data-root>/Data/Raw_Data/Battery_Archive/` and processed cycles at `<working-data-root>/Data/Data_Process_Output/features/`.

The source cohort has **138 cells and 314,457 recorded cycles**; screening retained **121 cells and 20,225 records**. The cycle-level reconciliation and deletion records are retained in the local release backup.

## 5. Code Availability

This repository contains processing and model code, lightweight labels, and split metadata. Large source data, AMOTF tensors, pretrained weights, and run outputs are stored separately.

## 6. Computational Environment

```bash
conda env create -f environment.yml
conda activate dinov3
```

`environment.yml` reconstructs a runnable environment; it is not an exact archive of the original experiment. `requirements.txt` supports a compatible Python 3.10 environment.

## 7. Reproducibility Workflow

1. Download and place the data. Set `BATTERY_SOH_DINO_DATA_ROOT` to the **absolute parent of `Data/`**.
2. Check the ordered labels, sample files, and cell-disjoint splits.
3. Build AMOTF if tensors are unavailable. Set `DINO_MODEL_DIR` to local pretrained DINOv3 ConvNeXt-Tiny weights, then train.

```bash
export BATTERY_SOH_DINO_DATA_ROOT="/absolute/path/to/working-data-root"
python tools/check_release_inputs.py
python tools/check_cell_disjoint_splits.py
python run_battery_soh_dino.py build_amotf --labels_csv data/soh_classification_results_portable.csv
export DINO_MODEL_DIR="/absolute/path/to/dinov3-convnext-tiny"
export RUNS_ROOT="$BATTERY_SOH_DINO_DATA_ROOT/Data/Model_Output"
bash run_cell_disjoint_5fold.sh
```

For one fold, set `LABELS_CSV=data/soh_classification_results_portable.csv` and `SPLIT_INDICES_JSON=data/cell_disjoint_5fold/fold_0/split_indices.json`, then run `bash run_cell_disjoint_single_fold.sh`. Both launchers use 50 epochs and save checkpoints. The historical manuscript metrics have **not** been established as cell-disjoint results.

## 8. Citation

Tian, H.; Tang, Y.; Tao, S.; Xia, C.; Lin, Z.; Lu, M.; Zhu, J.; Mo, H. “Automated screening of large-scale retired batteries without manual labeling via a pretrained vision model beyond the battery domain.” *Energy & Environmental Science*, accepted 9 December 2026. Article DOI, volume, and pages pending.

```bibtex
@unpublished{TianEtAlBatteryScreening2026,
  author = {Tian, Haoxiang and Tang, Yining and Tao, Shengyu and Xia, Chunqiu and Lin, Zhenglong and Lu, Minyan and Zhu, Jianguo and Mo, Huadong},
  title = {Automated screening of large-scale retired batteries without manual labeling via a pretrained vision model beyond the battery domain},
  year = {2026},
  note = {Accepted for publication in Energy \& Environmental Science on 9 December 2026; final bibliographic details pending}
}
```
