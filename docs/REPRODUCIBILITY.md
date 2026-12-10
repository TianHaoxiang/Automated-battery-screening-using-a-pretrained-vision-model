# Data placement and reproducibility workflow

This document describes the **public commands and their verification limits**. It does not imply that the manuscript's reported five-fold results have been regenerated. The historical fixed split differs from the clean manuscript; new verified cell-disjoint folds are documented in [the rerun record](CELL_DISJOINT_RERUN.md).

## 1. Set up the code and environment

Clone the GitHub repository and run from its root. `environment.yml` records the later reconstructed conda environment; `requirements.txt` is the pip alternative. CUDA support depends on the host. Check `python run_battery_soh_dino.py --help`, then `print_defaults` after setting the working-data root.

```bash
conda env create -f environment.yml
conda activate dinov3
export BATTERY_SOH_DINO_DATA_ROOT="$(pwd)/working_data"
python run_battery_soh_dino.py print_defaults
```

The environment variable is the absolute **parent of `Data/`**, not the `Battery_Archive` directory itself. It controls the root launcher defaults and lower-level resolution of historical relative `original_path` values. When unset, the historical local mount mapping is retained for compatibility. For direct calls to lower-level scripts, pass their explicit CLI paths and keep the same environment variable.

## 2. Inspect the Zenodo archives and arrange data

The original source-provenance files are listed in [README Section 4](../README.md#4-data-availability-and-placement). Download the curated archives from [Zenodo version 25044480](https://zenodo.org/records/25044480); use [version 20054162](https://zenodo.org/records/20054162) for the complete unfiltered source archive. Check the archive member prefixes before extracting; avoid nesting a top-level directory twice. The full source archive was inventoried: its 392 outer CSV members match the local source files byte for byte. The three nested RAR files list the same 392 CSV paths; their contents were not compared byte for byte.

```bash
tar -tzf battery-soh-dino_complete_dataset_20260506.tar.gz | head -30
tar -tzf battery-soh-dino_extract_feature_outputs_20260506.tar.gz | head -30
```

Arrange the raw/source dataset at `working_data/Data/Raw_Data/Battery_Archive/`. The separate historical feature archive begins with `outputs_analysis/features/`; treat it as a small example, outside the final 20,225-sample output tree. Fresh extraction writes to `working_data/Data/Data_Process_Output/features/<dataset>/samples/<cycle>/`. The final labels retain historical `no_title_outputs/features/...` relative paths, which the current launcher and model code resolve to this new location. The curated `Raw_Data.tar.gz` and the 18 `Data_Process_Output.tar.gz.part-*` volumes together supply verified, cycle-filtered raw files and all 20,225 processed directories. Join the volumes in filename order and verify the joined SHA-256 in Zenodo `manifest.json` before extraction, following `README_RELEASE.md`. The final labels define the curated version's cycle inclusion manifest. The [raw-data reconciliation](RAW_DATA_RECONCILIATION.md) reports the rerun and exact matches.

Run the read-only checker after placement:

```bash
python tools/check_release_inputs.py
# For metadata inspection before data download:
python tools/check_release_inputs.py --skip-paths
```

The checker validates SOH labels, sample IDs, historical fixed-split row coverage, shared cell IDs, and the presence of every label-relative sample directory. It reports paired AMOTF NPZ availability; `--require-npz` enforces it after construction. `--require-cell-disjoint` treats the known archived split overlap as a failure. Run `python tools/check_cell_disjoint_splits.py` to verify the new five-fold files, including their CSV checksum and exactly-once test coverage. All split files are indexed by **the current CSV row order**; sorting or filtering the CSV without regenerating them invalidates them.

## 3. Data-quality screening and sample construction

`extract_features` dispatches `Data_Process_Codes/extract_Battery_Archive_feature.py`; `extract_dataset --dataset NAME` selects one wrapper. Use `--dry_run` to view the resolved command and paths first. The seven manuscript dataset names accepted by the launcher are `CALCE`, `HNEI`, `Oxford`, `SNL_LFP`, `SNL_NCA`, `SNL_NMC`, and `UL_Purdue`. `--skip_plots` is available for a cycle-screening audit; it preserves curve and index generation but omits PNG files.

```bash
python run_battery_soh_dino.py --dry_run extract_features
python run_battery_soh_dino.py --dry_run extract_dataset --dataset CALCE
python run_battery_soh_dino.py --dry_run screen_physics --export_csv
python run_battery_soh_dino.py --dry_run classify_soh --no_copy
```

Source processing examines complete-cycle eligibility and phase boundaries, aligns relative SOC, and writes sample curves. `screen_physics` applies the original charge/discharge curve-quality checks and writes `checked_charge_discharge_report.xlsx`. `classify_soh` reads that report, integrates discharge capacity, divides by the nominal cell capacity from `dataset_info.xlsx`, and writes `soh_classification_results.csv`. CALCE CC–CV transient repair is distinct from exclusion. The historical final 20,225-row model cohort is a subset of the broader classification result, so validate it with `tools/reconcile_samples.py` before using a fixed split. If creating a portable copy of an already labeled table, `make_portable_labels` accepts `--in_labels_csv`, `--reference_labels_csv`, and `--out_labels_csv`. Preserve the exact intended row order and verify sample IDs before using a split file.

## 4. AMOTF construction and training

The public main script accepts `build_amotf`, `train`, and `run_all`; the root launcher passes additional options to it. The dataset-combination script accepts `build_amotf` through `dataset_build_amotf` and `dataset_sweep`. Match `--max_points` when building and loading NPZ files. Each complete cycle needs both charge and discharge representations. The manuscript defaults are `m=5`, `tau=1`, spans `1,2,4,8`, and 2,000 points per phase.

```bash
python run_battery_soh_dino.py --dry_run build_amotf --labels_csv data/soh_classification_results_portable.csv
python run_battery_soh_dino.py --dry_run train \
  --labels_csv data/soh_classification_results_portable.csv \
  --runs_root "$BATTERY_SOH_DINO_DATA_ROOT/Data/Model_Output" \
  --split_indices_json data/cell_disjoint_5fold/fold_0/split_indices.json \
  --input_mode amotf_npz --finetune_backbone \
  --epochs 50 --batch_size 24 --lr 5e-4 --weight_decay 1e-4 \
  --backbone_lr_mult 0.1 --seed 42
```

`run_all` performs AMOTF construction and its AMOTF/PNG comparison route. `dataset_build_amotf` and `dataset_sweep` are separate progressive dataset-combination experiments. `--quick_judge` on `stability_fold1` is a first-batch/checkpoint engineering probe. A full `stability_fold1 --epochs 50` uses the bundled fixed split; the split is **64:16:20 by rows with overlapping cells**, so it is not the manuscript's 7:1:2 cell-disjoint fold. The stability launcher also enables class weighting, which Supplementary Table S6 did not explicitly archive as the main-run setting. Do not treat either stability command as a validated manuscript reproduction.

The main CLI defaults to 10 epochs, so `--epochs 50` must be explicit for a manuscript-length run. Its legacy automatic five-fold branch is cycle-level stratified and uses `val_ratio=0.2`, yielding about 64:16:20; it is now blocked by default when `matched_cell_id` exists. Use the new `data/cell_disjoint_5fold/fold_*/split_indices.json` files or run `bash run_cell_disjoint_5fold.sh` with `DINO_MODEL_DIR` and `RUNS_ROOT` set. Those files were checked against the exact ordered labels CSV and approach 7:1:2 by rows. They are a newly generated experimental partition; they cannot prove that the manuscript's historical metrics used the same folds. See [the rerun record](CELL_DISJOINT_RERUN.md).

## 5. Verify outputs and scope

Inspect `<runs_root>/<run_name>/<input_mode>/run_manifest.json`, `metadata.json`, `summary.json`, `fold_*/split_indices.json`, metrics, and logs. Record source archive checksums, CSV hash, pretrained checkpoint identity, environment, and random seed. Compare each fold's `matched_cell_id` sets before interpreting metrics. The code supports the published extraction/build/training/sweep routes, but the public repository does not establish a single-command reproduction for all representation/backbone comparisons, external validation, or manuscript figures.
