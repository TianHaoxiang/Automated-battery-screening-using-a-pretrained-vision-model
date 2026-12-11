# Manuscript-to-code terminology map

Source of scientific terms: `Manuscript_clean.docx` and `Supplementary_Information_clean.docx` in the author-provided EE-ART-06-2026-003543 archive. The documents are used as evidence, not copied into this repository. The table distinguishes public-facing wording from historical interfaces that must remain stable.

| Manuscript term and meaning | Public code or release term | Treatment |
| --- | --- | --- |
| Retired battery screening | `battery-soh-dino`, SOH classification | Use the manuscript phrase in prose; retain executable and repository names. |
| Label-free screening | Labels CSV and supervised `assigned_class` | State precisely that *deployment* needs no additional manual labeling; training uses SOH labels. |
| Condition-agnostic framework | Multi-source training and `dataset_sweep` | Describe the studied heterogeneous conditions, without claiming universal transfer. |
| Capacity-based SOH classification | `soh`, `assigned_class` | A: SOH ≤ 0.8; B: 0.8 < SOH ≤ 0.9; C: SOH > 0.9. Keep CSV fields stable. |
| Amplitude-aware multi-span ordinal transition field (AMOTF) | `amotf`, AMOTF NPZ paths | Use AMOTF in documentation and help. `CMAOTN` in historical paths/archives is a compatibility identifier, not a second current method. |
| Current sparse AMOTF | Historical `AMOTF v2` dense field | Explain version history; do not rename archived files, results, or checkpoints. |
| DINOv3 ConvNeXt-Tiny | `facebook/dinov3-convnext-tiny-pretrain-lvd1689m`, `hf_model_id` | Name the actual pretrained backbone, not “DINOv3-style.” |
| Pretrained vision model beyond the battery domain | Hugging Face model identifier | Describe the pretraining source as outside the battery domain; avoid implying battery-specific pretraining. |
| Single charge–discharge cycle | `sample_id`, `cycle_index`, `curve.csv` | One qualified complete cycle is one prediction sample. |
| Data quality screening / physical-curve screening | `Data_Process_Codes/`, QC reports | Separate complete-cycle eligibility, physical-curve exclusion, and CALCE transient repair. |
| Multi-source heterogeneous dataset | Seven dataset-specific extraction wrappers | Report 138 raw cells / 314,457 raw cycles separately from 121 retained cells / 20,225 records. |
| Relative SOC alignment | `soc_horizontal` filenames | Keep historical filenames; explain that they denote relative SOC alignment. |
| Charge/discharge feature fusion | `fusion=concat` | Charge and discharge are encoded separately and their features concatenated. |
| Five-fold cross-validation | `kfold=5` | Do not equate this flag with verified cell-disjoint manuscript folds; see audit. |
| Signal normalization | Voltage min–max; current max absolute value | This precedes AMOTF construction. |
| AMOTF NPZ input normalization | `npz_norm=log1p_minmax` | This is a separate post-encoding loader transformation, not the signal normalization above. |

No CSV header, checkpoint path, class name, method computation, or experiment identifier was renamed in this documentation update.
