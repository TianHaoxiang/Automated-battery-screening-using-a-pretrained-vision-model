# Automated screening of large-scale retired batteries without manual labeling via a pretrained vision model beyond the battery domain

**Associated manuscript:** *Automated screening of large-scale retired batteries without manual labeling via a pretrained vision model beyond the battery domain* (accepted for publication in *Energy & Environmental Science* on 9 December 2026; final bibliographic details pending).

**Authors:** Haoxiang Tian¹ ⁷, Yining Tang³ ⁷ *, Shengyu Tao² *, Chunqiu Xia², Zhenglong Lin⁴, Minyan Lu⁵, Jianguo Zhu¹ *, Huadong Mo⁶ *. Haoxiang Tian and Yining Tang contributed equally (⁷); * denotes correspondence in the manuscript.

¹ School of Electrical and Computer Engineering, The University of Sydney, Sydney, Australia. ² Department of Electrical Engineering, Chalmers University of Technology, Gothenburg, Sweden. ³ School of Engineering, Stanford University, California, USA. ⁴ Department of Physics, University of Illinois at Urbana-Champaign, Urbana, IL, USA. ⁵ Xiamen Lijing New Energy Technology Co., Ltd., Xiamen, China. ⁶ School of Systems and Computing, The University of New South Wales, Canberra, Australia.

**Code:** [GitHub repository](https://github.com/TianHaoxiang/Automated-battery-screening-using-a-pretrained-vision-model) · **Curated data and release materials:** [Zenodo version 25044480](https://zenodo.org/records/25044480), [DOI: 10.5281/zenodo.25044480](https://doi.org/10.5281/zenodo.25044480) · **Original full source archive:** [Zenodo version 20054162](https://zenodo.org/records/20054162)

## 1. Project Overview

This repository supports preliminary **capacity-based state-of-health (SOH) classification** of retired batteries from one complete, physically valid charge–discharge cycle. A data-quality screening stage selects eligible cycles, aligns charge and discharge signals by relative state of charge (SOC), and constructs an **amplitude-aware multi-span ordinal transition field (AMOTF)** for each phase. A **DINOv3 ConvNeXt-Tiny** backbone pretrained beyond the battery domain extracts phase features; concatenated features feed a three-class head. The framework is condition-agnostic across the heterogeneous sources studied in the manuscript.

“Label-free” describes deployment without additional manual reading or labeling of a battery's historical information. Supervised SOH labels are used for model training and evaluation. The model does not shorten the physical time required to obtain a charge–discharge cycle. Its output supports preliminary screening; reuse, repurposing, and recycling decisions also require safety and application-specific assessment. A **cycle** is the input and prediction unit, while a **cell** is the grouping unit required for leakage-free evaluation.

The manuscript reports five-fold cross-validation accuracy **0.9626**, macro-F1 **0.9462**, and AUC **0.9931**. A [local re-evaluation of five historical fine-tuned checkpoints](docs/MODEL_TRAINING_VALIDATION.md) matched these rounded numbers, but the saved folds shared cell IDs across training and test and used inputs different from this curated release. New [cell-disjoint five-fold files](docs/CELL_DISJOINT_RERUN.md) cover all 20,225 cycles and 121 cells; they are a new experiment partition, not evidence that the historical manuscript metrics came from cell-disjoint evaluation.

## 2. Repository Structure

This is the structure of **Git-tracked files**, with related files abbreviated; generated data and Zenodo downloads are excluded:

```text
.
├── README.md, environment.yml, requirements.txt, .gitignore
├── run_battery_soh_dino.py                 # root command dispatcher
├── run_cell_disjoint_5fold.sh              # cell-grouped training launcher
├── stability_fold1_50epochs.sh             # engineering single-fold launcher
├── release_metadata_20261210.json          # curated release metadata
├── data/
│   ├── soh_classification_results_portable.csv
│   ├── stability_fold1_split_indices.json  # historical overlapping split
│   └── cell_disjoint_5fold/                # five new cell-disjoint splits and manifest
├── Data_Process_Codes/                     # source extraction and data-quality screening
│   ├── battery_archive_feature_lib.py
│   ├── extract_Battery_Archive_feature.py
│   ├── extract_{CALCE,HNEI,Oxford,SNL_LFP,SNL_NCA,SNL_NMC,UL_Purdue}_feature.py
│   ├── check_charge_discharge_physics.py, soh_classify_samples.py
│   └── export_batteryarchive_all_cells.py, extract_fm_lists.py, _bootstrap.py
├── Model_Codes/                            # AMOTF construction and training CLIs
│   ├── soh_dino_amotf_npz_soc_horizontal.py
│   ├── create_cell_disjoint_splits.py
│   ├── soh_dino_amotf_npz_dataset_cycles_all_classes_soc_horizontal.py
│   └── soh_dino_amotf_npz_horiz_train_core.py
├── tools/                                   # release checks, sample comparison, cycle cleanup
│   ├── check_release_inputs.py
│   ├── check_cell_disjoint_splits.py
│   ├── reconcile_samples.py, compare_curves.py
│   └── build_curated_raw_data.py, attach_historical_model_inputs.py
├── tests/test_amotf_normalization.py
└── docs/                                    # release and consistency notes
```

Neither `Data_Process_Output/` nor `Model_Output/` is tracked in the GitHub root. Both belong under a separate `Data/` working directory when their outputs are actually generated.

The working-data tree shown below is **created locally** after download and processing. None of its large files are tracked on GitHub:

```text
<working-data-root>/Data/
├── Raw_Data/Battery_Archive/               # source CSVs and dataset_info.xlsx
├── Data_Process_Output/features/           # created by extraction
│   └── <dataset>/samples/<cycle>/
│       ├── curve.csv, charge.png, discharge.png
│       └── amotf/amotf_{charge,discharge}.npz  # generated or supplied if available
```

`Data/Model_Output/` is created only if a model run produces output, so it is absent from the tree above. The final labels preserve their historical `no_title_outputs/features/...` paths; the launcher and model code resolve these to `Data/Data_Process_Output/features/...` when `BATTERY_SOH_DINO_DATA_ROOT` points to `<working-data-root>`. The [curated Zenodo version](https://zenodo.org/records/25044480) supplies both cycle-filtered raw CSVs and all 20,225 final sample directories. The [original full-source version](https://zenodo.org/records/20054162) holds the unfiltered source cohort and a small extracted-feature example. Join the 18 `Data_Process_Output.tar.gz.part-*` files in filename order, verify the joined SHA-256 against Zenodo `manifest.json`, then extract `Raw_Data.tar.gz` and the joined `Data_Process_Output.tar.gz` into the same working-data root. Run `tools/check_release_inputs.py` before training. See [data placement and limitations](docs/REPRODUCIBILITY.md) and the [raw-data reconciliation](docs/RAW_DATA_RECONCILIATION.md).

A typical generated run contains `<runs_root>/<run_name>/<input_mode>/metadata.json`, `run_manifest.json`, `summary.json`, `fold_*/split_indices.json`, metrics, logs, and checkpoints. AMOTF construction writes paired NPZ files under each cycle's `amotf/` directory. These outputs are local artifacts, not Git-tracked inputs.

## 3. Folder-Level Description

| Path | Purpose | Principal input → output |
| --- | --- | --- |
| `Data_Process_Codes/` | Source-specific complete-cycle extraction and data-quality preparation | Source cycling records → sample curves, images, index tables, summaries |
| `Data_Process_Codes/check_charge_discharge_physics.py` | Original charge/discharge curve quality check | Extracted cycle curves → accepted sample report |
| `Data_Process_Codes/soh_classify_samples.py` | Original capacity integration and three-class labeling | Accepted sample report and cell metadata → SOH labels |
| `Model_Codes/soh_dino_amotf_npz_soc_horizontal.py` | Main AMOTF builder and classifier CLI | Final labels and cycle directories → AMOTF NPZ, fold metrics and checkpoints |
| `Model_Codes/soh_dino_amotf_npz_dataset_cycles_all_classes_soc_horizontal.py` | Progressive dataset-combination experiments | Final labels and encoded samples → sweep runs and aggregates |
| `Model_Codes/soh_dino_amotf_npz_horiz_train_core.py` | Lower-level training and comparison implementation | Encoded cycle samples → training artifacts |
| `run_battery_soh_dino.py` | Dispatches commands from the repository root to the above scripts | CLI options → underlying script; it is not a separate method |
| `data/` | Ordered labels, an archived fixed split, and new cell-disjoint five-fold splits | 20,225 cycle rows; indices into that exact row order |
| `docs/` | Terminology, data placement, Zenodo release, and consistency findings | Release documentation |

Historical identifiers such as `CMAOTN` in archived paths are retained for compatibility; the manuscript's method name is **AMOTF**. `AMOTF v2` denotes a former dense-field implementation in Git history, while the current code uses sparse AMOTF construction. The loader's `log1p_minmax` transformation of AMOTF NPZ channels occurs **after** signal normalization and encoding. See the [terminology map](docs/TERMINOLOGY.md).

## 4. Data Availability and Placement

Supplementary Table S1 reports seven public source datasets containing **138 raw cells and 314,457 recorded cycles** across four cathode chemistries, three cell formats, and 0.74–3.4 Ah nominal capacities. Data-quality screening retained **121 cells and 20,225 qualified cycle-level records**. Raw recorded cycles are not the model-training sample count.

| Dataset | Chemistry | Cell format | Nominal capacity (Ah) | Raw cells | Raw cycles | Retained cells | Retained records |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| HNEI | Graphite / NMC–LCO | Cylindrical (18650) | 2.8 | 15 | 15,427 | 14 | 10,536 |
| SNL LFP | Graphite / LFP | Cylindrical (18650) | 1.1 | 30 | 168,645 | 30 | 3,202 |
| SNL NCA | Graphite / NCA | Cylindrical (18650) | 3.2 | 24 | 31,290 | 20 | 640 |
| SNL NMC | Graphite / NMC | Cylindrical (18650) | 3.0 | 32 | 76,655 | 32 | 1,603 |
| Oxford | Graphite / LCO | Pouch | 0.74 | 8 | 519 | 8 | 313 |
| CALCE | Graphite / LCO | Prismatic | 1.35 | 7 | 12,480 | 7 | 3,773 |
| UL Purdue | Graphite / NCA | Cylindrical (18650) | 3.4 | 22 | 9,441 | 10 | 158 |
| **Total** | | | | **138** | **314,457** | **121** | **20,225** |

The workflow checks complete-cycle eligibility, splits charge and discharge phases, applies physical-curve screening, aligns relative SOC, then resamples and normalizes valid signals. CALCE CC–CV transition repair is a corrective step for usable transients; it is distinct from sample exclusion. Supplementary Table S3 and Note 1 define the criteria. The labels CSV contains `sample_id`, `original_path`, `matched_cell_id`, `soh`, and `assigned_class`; classes are **A: SOH ≤ 0.8**, **B: 0.8 < SOH ≤ 0.9**, and **C: SOH > 0.9**.

The [original Zenodo version](https://zenodo.org/records/20054162) lists these source-provenance files (checked against its public API):

| Archive | Contents and purpose | Suggested local placement | Needed for |
| --- | --- | --- | --- |
| `battery-soh-dino_project_20260506.tar.gz` | Historical code snapshot, including a `battery-soh-dino/` root | Separate comparison directory; use current GitHub checkout for code | Provenance only |
| `battery-soh-dino_complete_dataset_20260506.tar.gz` | Original source-data archive; 392 raw CSV members across nine dataset directories, plus three nested RAR files, `dataset_info.xlsx`, and `.DS_Store`; published size 2.45 GB | Place its `Battery_Archive/` root under `<working-data-root>/Data/Raw_Data/` | Source reprocessing |
| `battery-soh-dino_extract_feature_outputs_20260506.tar.gz` | Small `outputs_analysis/features/` tree (21 archive entries, including one CALCE sample) | Merge under the dataset tree only after checking member paths | Example extraction outputs; insufficient alone for 20,225 labels |
| `battery-soh-dino_release_materials_20260506.tar.gz` | `release_materials_stage_manual/` with labels, split, metadata, and README | Separate comparison directory; GitHub already tracks current labels and split | Provenance and cross-check |

The full source archive inventory has been checked against the local originals: all 392 outer CSV members are byte-identical, and the three RAR files list the same 392 CSV paths. Seven directories match the manuscript's 138 source cells and 314,457 recorded cycles; the two Michigan directories hold 58 additional cells outside that cohort. None of the source archive members has the `no_title_outputs/features/...` paths required by the final labels. The [raw-data reconciliation](docs/RAW_DATA_RECONCILIATION.md) reports the full extraction, exact cycle-level cleanup, and verified [curated version](https://zenodo.org/records/25044480).

## 5. Code Availability

The public code is this GitHub repository. The Zenodo project archive is a dated snapshot and may differ from the current checkout. No manuscript or reviewer documents are distributed here. The repository keeps only lightweight CSV/JSON metadata; large source data, AMOTF tensors, model weights, run outputs, and caches belong in the local working-data tree or a separately documented release.

## 6. Computational Environment

The manuscript supplement reports a CUDA device, Python 3.10+, PyTorch ≥2.1, torchvision ≥0.16, transformers ≥4.38, NumPy ≥1.23, pandas ≥2.0, and scikit-learn ≥1.2. It does not archive an exact GPU model, CUDA driver/toolkit, or fully locked original environment. `environment.yml` and `requirements.txt` record a **later reconstruction environment**, including Python 3.10.19, PyTorch 2.5.1, torchvision 0.20.1, transformers 4.57.3, and other pinned packages. They should not be cited as the complete original manuscript environment. `environment.yml` requests CUDA 12.1; installation requires compatible hardware and drivers.

```bash
conda env create -f environment.yml
conda activate dinov3
# Alternatively, in a compatible Python 3.10 environment:
python -m pip install -r requirements.txt
```

## 7. Reproducibility Workflow

1. Clone the [GitHub repository](https://github.com/TianHaoxiang/Automated-battery-screening-using-a-pretrained-vision-model) and install the environment above.
2. Download the curated [Zenodo version 25044480](https://zenodo.org/records/25044480) archives. Join its 18 `Data_Process_Output.tar.gz.part-*` files in filename order as directed by `README_RELEASE.md`, verify the joined SHA-256, and extract it alongside `Raw_Data.tar.gz` into one working-data root. Set `BATTERY_SOH_DINO_DATA_ROOT` to that **absolute parent working-data directory**. The old mount mapping remains a fallback when this variable is unset.
3. If working from source cycling records, run `extract_features`, `screen_physics`, and `classify_soh` in that order. The source-specific wrappers call shared routines in `Data_Process_Codes/`. The physical screen writes accepted-cycle reports; the SOH script integrates discharge capacity and assigns classes using cell metadata. The final 20,225-row table is a documented subset of that broader output; the curated release uses it as an explicit cycle inclusion manifest and reproduces all rows exactly. See the [row-level reconciliation](docs/RAW_DATA_RECONCILIATION.md).
4. Run `python tools/check_release_inputs.py` to check the 20,225 label-relative directories, paired AMOTF files, and SOH labels. Run `python tools/check_cell_disjoint_splits.py` to verify all five new folds, including cell exclusivity and exact test coverage.
5. Build AMOTF with `build_amotf`, then train with `train`. `run_all` combines AMOTF construction with its documented comparison route. `dataset_build_amotf` and `dataset_sweep` support progressive dataset-combination experiments. `make_portable_labels` converts an existing ordered labels file; it does not create SOH ground truth.
6. Review each run's manifest, split indices, dropped-record counts, metrics, and checkpoints. The [audit](docs/CONSISTENCY_AUDIT.md) explains why the historical results do not verify the manuscript's cell-disjoint five-fold protocol.

```bash
export BATTERY_SOH_DINO_DATA_ROOT="$(pwd)/working_data"
python run_battery_soh_dino.py --help
python run_battery_soh_dino.py print_defaults
python tools/check_release_inputs.py
python tools/check_cell_disjoint_splits.py
python run_battery_soh_dino.py --dry_run extract_dataset --dataset CALCE
python run_battery_soh_dino.py --dry_run screen_physics --export_csv
python run_battery_soh_dino.py --dry_run classify_soh --no_copy
python run_battery_soh_dino.py --dry_run build_amotf --labels_csv data/soh_classification_results_portable.csv
python run_battery_soh_dino.py --dry_run train --labels_csv data/soh_classification_results_portable.csv --runs_root "$BATTERY_SOH_DINO_DATA_ROOT/Data/Model_Output" --split_indices_json data/cell_disjoint_5fold/fold_0/split_indices.json --epochs 50
```

Remove `--dry_run` only after the data check passes and you have reviewed the command. The launcher passes options through to the lower-level scripts. For all five new folds, set `DINO_MODEL_DIR` to a local pretrained DINOv3 ConvNeXt-Tiny model directory and `RUNS_ROOT` to the output directory, then run `bash run_cell_disjoint_5fold.sh`. The training CLI rejects cell overlap by default when labels contain `matched_cell_id`; `--allow_cell_overlap` is reserved for explicit historical diagnostics. The archived `stability_fold1` split still overlaps cells. The newly generated folds closely match the manuscript's 7:1:2 row ratio, but do not establish that the historical reported metrics used these folds. The [new-run record](docs/CELL_DISJOINT_RERUN.md) identifies the pretrained weight source and checks, while [training validation](docs/MODEL_TRAINING_VALIDATION.md) records the historical checkpoint recheck.

For the reported AMOTF method, Supplementary Table S4 specifies **m = 5**, **τ = 1**, **K = {1, 2, 4, 8}**, 2,000 points per phase, 120 ordinal states, a 120 × 120 transition matrix, and a 120 × 120 × 8 tensor per phase. Voltage uses min–max scaling to [0, 1]; current is divided by its maximum absolute value; transition weighting is **1 + EMD**. Charge and discharge are encoded separately, projected to a 224 × 224 × 3 backbone input, and fused by feature concatenation. Supplementary Table S6 reports AdamW, learning rate 5e-4, weight decay 1e-4, batch size 24, 50 epochs, seed 42, and a 0.1 backbone learning-rate multiplier. The paper does not explicitly archive whether optional class weighting was enabled.

## 8. Citation

**Article (accepted manuscript):** Tian, H.; Tang, Y.; Tao, S.; Xia, C.; Lin, Z.; Lu, M.; Zhu, J.; Mo, H. “Automated screening of large-scale retired batteries without manual labeling via a pretrained vision model beyond the battery domain.” *Energy & Environmental Science*, accepted for publication (9 December 2026). Add the article DOI, volume, pages, and publication year when the journal assigns them.

```bibtex
@unpublished{TianEtAlBatteryScreening2026,
  author = {Tian, Haoxiang and Tang, Yining and Tao, Shengyu and Xia, Chunqiu and Lin, Zhenglong and Lu, Minyan and Zhu, Jianguo and Mo, Huadong},
  title = {Automated screening of large-scale retired batteries without manual labeling via a pretrained vision model beyond the battery domain},
  year = {2026},
  note = {Accepted for publication in Energy \& Environmental Science on 9 December 2026; final bibliographic details pending}
}
```

**Curated data and code release:** Tian, H. *Automated screening of large-scale retired batteries: curated 20,225-cycle data and code*. Zenodo (2026). DOI: [10.5281/zenodo.25044480](https://doi.org/10.5281/zenodo.25044480). The [original full-source version](https://doi.org/10.5281/zenodo.20054162) remains available. These are dataset DOIs, not the article DOI.

**Acknowledgements:** The manuscript acknowledges the BLESS project under Horizon Europe Marie Skłodowska-Curie Actions (Grant 101283078), the Australian Economic Accelerator Ignite Grant “Health status estimation and resilient closed-loop supply chain for retired electric vehicle batteries” (IG240100338), and the ACT Government Renewable Energy Innovation Fund project “Online health monitoring and anomaly detection in li-ion batteries via trustworthy AI.” Source-data reuse is subject to each provider's policies, including [BatteryArchive.org](https://www.batteryarchive.org/).
