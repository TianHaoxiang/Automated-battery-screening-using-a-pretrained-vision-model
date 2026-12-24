# Automated screening of large-scale retired batteries without manual labeling via a pretrained vision model beyond the battery domain

This repository provides the data-processing and modeling code for the manuscript by Tian *et al.* in *Energy & Environmental Science*. The associated [Zenodo data release](https://zenodo.org/records/25151555) contains the source records and processed model inputs. The publisher's proof gives the article DOI `10.1039/d6ee06163j`; final volume and page information is pending.

## 1. Project Overview

The project is organized into two main technical parts:

1. Data processing, in which raw cycling records are extracted and screened step by step into modeling-ready data files. The released raw measurements are CSV tables with an Excel metadata workbook.
2. Model building, in which the processed data are used for training, testing, and benchmarking experiments.

The current data processing route is:

`Data/Raw_Data/Battery_Archive → complete-cycle extraction → physical-curve screening → SOH classification → Data/Data_Process_Output/features → AMOTF inputs → Data/Model_Output`

This repository implements the processing and modeling route shown above.

## 2. Repository Structure

```text
.
├── Data_Process_Output/       processing code, release metadata, and ordered labels
│   ├── Data_Process_Codes/
│   ├── data/
│   ├── tools/
│   └── release_metadata_public.json  historical release metadata
├── Model_Output/              model code, split metadata, checks, and launchers
│   ├── Model_Codes/
│   ├── data/
│   ├── tests/
│   ├── tools/
│   ├── run_cell_disjoint_5fold.sh
│   ├── run_cell_disjoint_single_fold.sh
│   └── stability_fold1_50epochs.sh
├── run_battery_soh_dino.py    shared workflow dispatcher
├── environment.yml
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

The two top-level folders contain the processing and model code with small metadata files. Large raw data, processed curves, AMOTF tensors, pretrained weights, and training outputs are distributed or stored separately. No empty directory is tracked.

The source code is released under the [MIT License](LICENSE). The Zenodo dataset and upstream battery datasets have their own data-use terms; consult those records before reusing the data.

## 3. Folder-Level Description

| Path | Contents |
| --- | --- |
| `Data_Process_Output/Data_Process_Codes/` | Dataset-specific extraction, complete-cycle and physical-curve checks, SOH classification. |
| `Data_Process_Output/data/` | Ordered 20,225-row portable label table. |
| `Data_Process_Output/tools/` | Release input and sample-path checks. |
| `Data_Process_Output/release_metadata_public.json` | Historical metadata from the original 2026 release. |
| `Model_Output/Model_Codes/` | AMOTF construction, DINOv3 model training, and split generation. |
| `Model_Output/data/` | Five cell-disjoint split files and the historical stability split file. |
| `Model_Output/tests/` and `Model_Output/tools/` | AMOTF and split checks. |
| `Model_Output/*.sh` | Training launchers. |
| `run_battery_soh_dino.py` | Shared command entry point for extraction, AMOTF construction, and training. |

Historical Python filenames remain recognizable for compatibility; **AMOTF** and **DINOv3 ConvNeXt-Tiny** are the manuscript terms used in documentation.

### AMOTF construction choices

The default `--field_mode legacy` preserves the repository's existing weighted-count implementation and the layout of the released AMOTF inputs. `--field_mode scalar_span_log` is an optional implementation of the manuscript's scalar span difference and row-normalized transition matrices. It uses `D_t^(k) = |s(t+k)-s(t)|` and the explicit logarithmic weight `w(D) = 1 + log(1+D)` on the preprocessed signal. This choice specifies the manuscript's otherwise unspecified logarithmic weight; it is an alternative method and has not been used to verify the reported metrics. Its output goes to a separate `amotf_scalar_span_log/` directory, so it does not replace the released inputs.

After placing the Zenodo data under `BATTERY_SOH_DINO_DATA_ROOT`, build the optional representation with:

```bash
python run_battery_soh_dino.py build_amotf \
  --labels_csv Data_Process_Output/data/soh_classification_results_portable.csv \
  --field_mode scalar_span_log
```

To train on those generated inputs, set `AMOTF_FIELD_MODE=scalar_span_log` before using the cell-disjoint launchers below. Leave that variable unset for the original implementation.

The default model keeps the existing two-layer 1×1 convolution/GELU channel adapter (`CHAN_PROJ=mlp`) and linear classifier (`HEAD_MODE=linear`). Two independent alternatives are available: `CHAN_PROJ=conv_sigmoid` selects one 1×1 convolution followed by sigmoid, and `HEAD_MODE=norm_dropout_linear` selects LayerNorm, dropout (`p=0.1`), then a linear classifier. For example, after building the desired AMOTF inputs, run `CHAN_PROJ=conv_sigmoid HEAD_MODE=norm_dropout_linear bash Model_Output/run_cell_disjoint_5fold.sh`. These alternatives are separate configurations; the manuscript metrics have not been verified for them.

The SOH-classification source names its internal denominator `initial_capacity` to match the manuscript formula. It continues to read the same metadata capacity values and to write the published `nominal_capacity` CSV column, so this naming change does not alter SOH values, class labels, or split-file checksums.

## 4. Data Availability and Placement

Download the current [Zenodo release, DOI: 10.5281/zenodo.25151555](https://zenodo.org/records/25151555). It provides a single `Raw_Data.tar.gz`, 69 numbered `Data_Process_Output.tar.gz.part-*` files, `README_RELEASE.md`, and `manifest.json`. The [original record](https://zenodo.org/records/20054162) remains part of the release history; use the current release for the reproducibility steps below. The old DOI and 20,295-count paths in `Data_Process_Output/release_metadata_public.json` describe that historical release, not the current dataset.

If the downloaded Zenodo `README_RELEASE.md` shows commands beginning with `python Data_Process_Codes/`, use the corrected repository paths under `Data_Process_Output/Data_Process_Codes/` in Section 5 below.

The original seven-dataset manuscript inventory has **314,457 source-index cycles**. The released `Raw_Data.tar.gz` keeps the source-format records, except for 70 manually excluded HNEI cycle indices, giving **314,387 source-index cycles**. This is source data for rerunning the screening pipeline, rather than a package containing only the final 20,225 cycles. The processed archive contains the final curves, SOH values and classes, charge/discharge images, and AMOTF inputs. `README_RELEASE.md` documents extraction and checksums. Code and audit files are not included in this Zenodo release.

Extract both archives into the same working-data root:

```bash
mkdir -p /absolute/path/to/working-data-root
tar -xzf Raw_Data.tar.gz -C /absolute/path/to/working-data-root
cat Data_Process_Output.tar.gz.part-* > Data_Process_Output.tar.gz
tar -xzf Data_Process_Output.tar.gz -C /absolute/path/to/working-data-root
export BATTERY_SOH_DINO_DATA_ROOT=/absolute/path/to/working-data-root
```

This creates `Data/Raw_Data/Battery_Archive/` and `Data/Data_Process_Output/features/` beneath that working-data root. Generated model runs belong under `Data/Model_Output/` there; they are not GitHub-tracked files.

## 5. Data Processing and Sample Definition

From the GitHub repository root, use a separate scratch directory to reproduce the released sample count without overwriting archived processed inputs:

```bash
python Data_Process_Output/Data_Process_Codes/extract_Battery_Archive_feature.py \
  --root_dir "$BATTERY_SOH_DINO_DATA_ROOT/Data/Raw_Data" \
  --out_dir scratch/features --mode all_cycles --skip_plots
python Data_Process_Output/Data_Process_Codes/check_charge_discharge_physics.py \
  --root scratch/features --out_dir scratch/screening \
  --export_csv --include_curve_only
python Data_Process_Output/Data_Process_Codes/soh_classify_samples.py \
  --report_xlsx scratch/screening/checked_charge_discharge_report.xlsx \
  --meta_xlsx "$BATTERY_SOH_DINO_DATA_ROOT/Data/Raw_Data/Battery_Archive/dataset_info.xlsx" \
  --out_dir scratch/classification --no_copy
```

For the current release, extraction indexes **314,387** cycles, identifies **44,305** complete-cycle records, physical-curve screening passes **20,236**, and SOH classification returns **20,225** samples. The final sample IDs, cell IDs, cycle indices, capacities, SOH values, and classes have been compared with the manuscript label table. The source script names are preserved even where they use older internal terminology.

## 6. Computational Environment

```bash
conda env create -f environment.yml
conda activate dinov3
```

`requirements.txt` is an alternative dependency list for a compatible Python environment. The pretrained model expected by the manuscript is `facebook/dinov3-convnext-tiny-pretrain-lvd1689m`; provide an accessible local copy through `DINO_MODEL_DIR`. The weights are not stored in GitHub or this Zenodo release.

## 7. Reproducibility Workflow

After extracting the Zenodo files and activating the environment, verify the labels, sample paths, AMOTF inputs, and five cell-disjoint split files:

```bash
python Data_Process_Output/tools/check_release_inputs.py \
  --data-root "$BATTERY_SOH_DINO_DATA_ROOT" --require-npz
python Model_Output/tools/check_cell_disjoint_splits.py \
  --labels_csv Data_Process_Output/data/soh_classification_results_portable.csv \
  --splits_dir Model_Output/data/cell_disjoint_5fold
```

If AMOTF files must be regenerated, run:

```bash
python run_battery_soh_dino.py build_amotf \
  --labels_csv Data_Process_Output/data/soh_classification_results_portable.csv
```

For five-fold training, set the local model and output paths, then use the launcher:

```bash
export DINO_MODEL_DIR=/absolute/path/to/dinov3-convnext-tiny
export RUNS_ROOT="$BATTERY_SOH_DINO_DATA_ROOT/Data/Model_Output"
bash Model_Output/run_cell_disjoint_5fold.sh
```

The launcher uses 50 epochs per fold and the supplied cell-disjoint split files. The repository does not claim that a new run reproduces the manuscript's reported numerical metrics until that run has been verified.

## 8. Citation

Tian, H.; Tang, Y.; Tao, S.; Xia, C.; Lin, Z.; Lu, M.; Zhu, J.; Mo, H. “Automated screening of large-scale retired batteries without manual labeling via a pretrained vision model beyond the battery domain.” *Energy Environ. Sci.*, 2026, DOI: 10.1039/d6ee06163j. Accepted manuscript; volume and pages pending. The DOI and citation format are stated in the publisher's proof.

```bibtex
@article{Tian2026RetiredBatteryScreening,
  author  = {Tian, Haoxiang and Tang, Yining and Tao, Shengyu and Xia, Chunqiu and Lin, Zhenglong and Lu, Minyan and Zhu, Jianguo and Mo, Huadong},
  title   = {Automated screening of large-scale retired batteries without manual labeling via a pretrained vision model beyond the battery domain},
  journal = {Energy \& Environmental Science},
  year    = {2026},
  doi     = {10.1039/d6ee06163j},
  note    = {Accepted manuscript; volume and pages pending}
}
```

Data release: [Tian *et al.*, Zenodo, DOI: 10.5281/zenodo.25151555](https://doi.org/10.5281/zenodo.25151555).
