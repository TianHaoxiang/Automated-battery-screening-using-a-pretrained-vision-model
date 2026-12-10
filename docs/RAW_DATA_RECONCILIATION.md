# Raw data, sample differences, and curated release verification

This report covers a fresh run of the original extraction, physical-curve screening, and SOH classification scripts, followed by a second run on a **separate, cycle-filtered curated release**. The original Zenodo record and source archive were not modified. The final 20,225-row labels file is the explicit inclusion manifest for the curated release: extraction alone does not identify the final modeling cohort. See the [cell inventory](audit/raw_cell_manifest.csv), [file actions](audit/file_actions.csv), and [cycle deletion ledger](audit/removed_cycles.csv.gz).

## Source and full-data comparison

The published `battery-soh-dino_complete_dataset_20260506.tar.gz` has MD5 `27a9e96d28ba6626e963e4d05cb08db1` and SHA-256 `bb46f5ee232b0d9a36e2f8dc513bfd548b13f59bc9db9f1163ac9bd8843e40a8`. Its 392 outer CSV files from 196 cells were checked byte for byte against the local original source tree; all matched. Three nested RAR files list the same CSV paths, but their decompressed bytes were not separately compared. A byte-identical backup of the published tarball is retained outside the curated upload.

| Source dataset | Raw cells | Source index rows | Extracted `ok` | Final rows | Extracted `ok` outside final |
| --- | ---: | ---: | ---: | ---: | ---: |
| CALCE | 7 | 12,480 | 12,027 | 3,773 | 8,254 |
| HNEI | 15 | 15,427 | 14,438 | 10,536 | 3,902 |
| Oxford | 8 | 519 | 511 | 313 | 198 |
| SNL LFP | 30 | 168,645 | 3,415 | 3,202 | 213 |
| SNL NCA | 24 | 31,290 | 3,006 | 640 | 2,366 |
| SNL NMC | 32 | 76,655 | 1,943 | 1,603 | 340 |
| UL-Purdue | 22 | 9,441 | 9,035 | 158 | 8,877 |
| **Seven manuscript datasets** | **138** | **314,457** | **44,375** | **20,225** | **24,150** |
| Michigan Expansion | 18 | 6,545 | 6,414 | 0 | 6,414 |
| Michigan Formation | 40 | 21,241 | 20,403 | 0 | 20,403 |
| **All nine archive datasets** | **196** | **342,243** | **71,192** | **20,225** | **50,967** |

The full fresh extraction index contains 342,243 entries: 71,192 `ok`, 271,050 skipped, and one failed placeholder for a header-only time-series cell. The placeholder is not a raw waveform cycle. Every final sample ID appears once in the `ok` set, with matching cell ID and cycle index; none is missing or duplicated. Against the historical intermediate 20,295-row classification table, all 20,225 final rows match on cell ID, cycle index, nominal and measured capacity, SOH, and class. The intermediate table has 70 further rows, all from `HNEI_18650_NMC_LCO_25C_0-100_0.5/1.5C_j` (66 class A, four class C). Those rows have historical image and AMOTF files; the available records do not establish the reason for their exclusion from the final model cohort. The full extraction has 50,967 `ok` records outside the final cohort, including those 70.

The first fresh run used a local Python 3.13 / pandas 3.0.2 / NumPy 2.5.1 environment. It preserved the sample identities and all 20,225 final label comparisons, but changed nine final curve files at the byte level and caused two physical-screen differences. A second full run used pandas 2.3.3 and NumPy 1.26.4, matching the pinned library versions in `requirements.txt`. That run passed **45,031** cycles through the original physical screen and produced **20,295** classified rows. All 20,295 matched the historical intermediate table on sample ID, cycle, cell, nominal and measured capacity, SOH, and class, with zero extra or missing rows. No row has SOH exactly 0.8 or 0.9, where the historical script's strict comparisons differ from the manuscript's inclusive class boundaries. All **20,225/20,225** final-cohort curves matched their historical files byte for byte. The curated raw data was also run and fully verified with those library versions. The first-run dependency sensitivity is recorded rather than changing the extraction or screening rules.

## Exact cycle cleanup

The curated release retains only cycles named by the ordered final labels file in **both** each cell's `_timeseries.csv` and `_cycle_data.csv`. It retains 121 cells and 242 filtered CSV files; it omits the 150 whole CSV files belonging to 75 cells with no final sample. The retained-cell CSVs are filtered by cycle, so source files containing both retained and excluded cycles remain present. `dataset_info.xlsx` retains the 121 corresponding metadata rows. The three nested RAR files and `.DS_Store` are omitted from the curated version. The original backup remains intact.

The deletion ledger lists **323,149 distinct excluded cycle IDs** across the union of time-series and cycle-data records: 287,795 from mixed retained cells, 27,786 Michigan records, 6,436 from seven-dataset cells with no final sample, and 1,132 cycle-data-only IDs without a matching waveform. These are union counts, so they must not be subtracted directly from the paper's 314,457 recorded-cycle figure. No selected cycle is missing a cycle-data row. The [file actions CSV](audit/file_actions.csv) records original and draft SHA-256, selected cycles, and removed CSV rows for every source file; the [compressed cycle ledger](audit/removed_cycles.csv.gz) gives dataset, cell, cycle, reason, and source paths. Source measurements in retained rows are preserved; the cleanup changes membership only.

## Reproduction on the curated release

The original extraction, physical-screen, and SOH-classification scripts were rerun on the curated raw files with pandas 2.3.3 and NumPy 1.26.4. Extraction produced exactly **20,225 `ok`** cycle rows with zero skipped or failed rows. Physical screening passed **20,225/20,225**. Classification produced **20,225** rows: A **12,381**, B **4,502**, C **3,342**. A one-to-one comparison with the final labels found zero missing, extra, or duplicate sample IDs and zero mismatches in cell ID, cycle index, dataset, nominal capacity, measured capacity, SOH, class, SOH ratio, or class boundary. All **20,225/20,225 `curve.csv` files are byte-identical** to the historical processed samples.

The curated release also contains charge/discharge PNG and paired AMOTF NPZ inputs for all 20,225 samples. These **80,900 assets were copied from the historical local processed sample tree**, after the regenerated curve for each sample had matched byte for byte. Their individual source and destination hashes were checked and recorded locally; the images and AMOTF tensors were not regenerated in this audit. The input checker found zero missing sample directories and zero missing AMOTF pairs. No model training, five-fold evaluation, checkpoint, or manuscript result was regenerated or altered.

Detailed machine-readable comparisons and the complete audit ledger are included in the [curated Zenodo version](https://zenodo.org/records/25044480) as `Audit.tar.gz`. A byte-identical backup of the original full-source archive remains on the local server.
