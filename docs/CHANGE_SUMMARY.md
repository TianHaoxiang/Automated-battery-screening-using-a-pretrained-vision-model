# Curated release change summary

## GitHub checkout

The former `extract_feature/` wrappers and `lib/battery_archive_feature_lib.py` now live in `Data_Process_Codes/`, alongside the original physical-screen and SOH-classification scripts. The former `train/` scripts now live in `Model_Codes/`. The launcher, model path resolver, tests, and documentation use the new code locations. The lightweight `data/` labels and split remain in place. The older machine-specific metadata is preserved at `docs/audit/release_metadata_20260506.json`; `release_metadata_20261210.json` gives the curated version metadata. Generated `Data_Process_Output/` and `Model_Output/` are not tracked in the GitHub root or created as empty folders; the curated release has `Data/Data_Process_Output/` because processing generated it, and no `Data/Model_Output/` because no model run was performed.

`README.md` now has eight numbered sections, ending with `## 8. Citation`. It cites the paper as accepted by *Energy & Environmental Science* on 9 December 2026 without a fabricated article DOI, volume, issue, or pages. The manuscript terminology and exact reported results are retained. Documentation covers data placement, provenance, and known differences between the public split and the manuscript protocol.

The original scientific extraction, screening, capacity/SOH calculation, AMOTF construction, model architecture, and experimental results were not changed. New options to skip image rendering during a bulk audit and to include existing curve-only directories in an audit affect file generation/discovery, not eligibility or scientific thresholds. The curated release's PNG and AMOTF files reuse verified historical assets rather than claiming a new encoding run.

## Zenodo curated version

The local `zenodo_release_draft/backups/` holds a byte-identical backup of the original 2.45 GB source archive outside the upload. The Zenodo data archives contain a cycle-filtered `Data/Raw_Data/Battery_Archive/`, generated `Data/Data_Process_Output/`, per-cycle deletion records, per-file hashes, row-level sample comparisons, and model-input provenance. They retain 121 cells, 242 filtered CSVs, and exactly 20,225 selected cycles. The corresponding code is in this GitHub release branch rather than a Zenodo code archive. The original 392 source CSVs, the published archive, and the existing Zenodo record were not edited.

The [raw-data reconciliation](RAW_DATA_RECONCILIATION.md) reports all counts and limits, including the full-data rerun (45,031 physical-screen passes and 20,295 historical-matching intermediate labels). The [release documentation](ZENODO_RELEASE_PLAN.md) describes the curated Zenodo version 25044480. The GitHub changes are on a release branch; the main branch is unchanged.
