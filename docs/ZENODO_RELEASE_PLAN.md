# Zenodo curated release and archive provenance

The original [Zenodo version 20054162](https://zenodo.org/records/20054162) and its published files remain unchanged. [Curated version 25044480](https://zenodo.org/records/25044480) is a new version in the same record series. The original published raw archive is backed up byte for byte at `backups/original_complete_dataset_20260506.tar.gz` (SHA-256 `bb46f5ee232b0d9a36e2f8dc513bfd548b13f59bc9db9f1163ac9bd8843e40a8`). The curated version separates the raw source selection from generated cycle-level outputs.

## Release contents

| Path | Contents and provenance |
| --- | --- |
| `Data/Raw_Data/Battery_Archive/` | 121 retained cells, 242 CSVs filtered to the final 20,225 cycle IDs, and a 121-row `dataset_info.xlsx`. Original measured rows are preserved. |
| `Data/Data_Process_Output/` | Fresh extraction, physical-screen, and SOH-classification outputs for exactly 20,225 samples, the ordered final labels CSV, and 20,225 regenerated curves. PNG and AMOTF NPZ assets are copied from verified historical local outputs; see the provenance manifest. |
| `data_deletion_audit/` | Original/draft hashes per CSV, cycle-level removals with reasons, metadata removals, and summary counts. |
| `curated_reproduction/` and `curated_curve_comparison/` | Row-by-row label comparisons and 20,225 curve-byte comparisons. |
| `model_input_provenance/` | SHA-256 and source for each of 80,900 historical PNG/NPZ assets copied onto matching regenerated curves. |
| `backups/` | Original archive backup, kept outside the upload packages. |
| `release_archives/` | `Raw_Data.tar.gz`, 69 `Data_Process_Output.tar.gz.part-*` volumes that reassemble byte for byte into the verified data archive, `Audit.tar.gz`, README, and SHA-256 manifest. The corresponding code is available in the GitHub release branch. There is no `Model_Output/` because no completed model run was available when the data package was assembled. |

The [reconciliation report](RAW_DATA_RECONCILIATION.md) gives sample differences, exact deletion counts, and reproduction evidence. The GitHub [change summary](CHANGE_SUMMARY.md) lists code and documentation changes.

## Scope and citation

Data and code associated with “Automated screening of large-scale retired batteries without manual labeling via a pretrained vision model beyond the battery domain” by Haoxiang Tian, Yining Tang, Shengyu Tao, Chunqiu Xia, Zhenglong Lin, Minyan Lu, Jianguo Zhu, and Huadong Mo. The manuscript reports seven source datasets with 138 cells and 314,457 recorded cycles, yielding 121 cells and 20,225 final cycle-level modeling records. This **curated derivative** includes only raw cycles corresponding to those final records, plus their processed cycle inputs and audit logs. It is therefore narrower than the full source cohort described in the manuscript; the original Zenodo version remains the source-provenance reference. The PNG and AMOTF NPZ files were copied from historical local processed outputs after 20,225 regenerated curves matched byte for byte. The released data support cycle-level SOH classification inputs; they do not by themselves reproduce the manuscript's five cell-disjoint model-training folds.

The acceptance notice establishes publication acceptance in *Energy & Environmental Science* on 9 December 2026. No article DOI, volume, issue, or pages have been assigned in the provided materials; the README citation omits them. Cite this curated version using DOI [10.5281/zenodo.25044480](https://doi.org/10.5281/zenodo.25044480). Cite the original full-source version as DOI [10.5281/zenodo.20054162](https://doi.org/10.5281/zenodo.20054162) when source provenance is needed. The GitHub release branch contains matching code and documentation; the main branch was not changed.
