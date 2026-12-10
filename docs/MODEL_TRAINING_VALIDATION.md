# DINOv3 local training validation (10 December 2026)

The reconstructed `dinov3` conda environment is at `/mnt/storage/Disk3/THX/dinov3_conda` on the local server. It contains Python 3.10.19, PyTorch 2.5.1 with CUDA 12.1, transformers 4.57.3, timm 1.0.24, and peft 0.18.1. An NVIDIA RTX A6000 was available, `pip check` passed, the repository unit test passed, and the code compiled. This environment is a later reconstruction, not a preserved manuscript environment.

The `stability_fold1 --quick_judge` probe used all 20,225 labels and their paired AMOTF NPZ files. Data loading, NPZ preflight, split remapping, and data-loader construction succeeded. The fixed split comprised 12,944 training, 3,236 validation, and 4,045 test cycles, with overlapping cells between splits. Backbone initialization then stopped because the official `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` checkpoint was absent from the local cache. The official Hugging Face repository required access authorization; a Hugging Face mirror redirected to the restricted repository. No DINOv3 training epoch, checkpoint, metric, or manuscript five-fold result was produced.

The local `convnext_tiny-983f1562.pth` is a generic ConvNeXt checkpoint, and the existing `best.pt` files are historical fine-tuned outputs. Neither was substituted for the official pretrained DINOv3 checkpoint. Once access to that exact checkpoint is authorized, record its revision and file checksum before a new run. The bundled split is an engineering probe and cannot establish the manuscript's cell-disjoint five-fold result.

## Re-evaluation of local historical checkpoints

Five historical `best.pt` checkpoints were found in the local `optimized_dense_m5_log1p_minmax_5fold/amotf_npz` run. On 10 December 2026, the saved DINOv3 ConvNeXt-Tiny model state was loaded strictly into the repository's classifier architecture and evaluated again against the saved test indices. The evaluation used the run's original `dense_field_m5` paired AMOTF NPZ inputs, batch size 24, PyTorch 2.5.1, transformers 4.57.3, and an RTX A6000. This was **inference with already fine-tuned checkpoints**, not a new training experiment or a fresh evaluation of a newly trained model.

The [machine-readable recheck result](audit/local_dinov3_checkpoint_recheck.json) records checkpoint SHA-256 values, per-fold metrics, and probability differences.

The historical label table and the current 20,225-row portable label table agree row by row on sample ID and class. The historical run excluded one HNEI cycle (`HNEI_18650_NMC_LCO_25C_0_100_0_5_1_5C_n__cyc644__all_cycles`), leaving 20,224 unique cycles across the five test folds. All saved split indices mapped to the saved prediction rows. Re-evaluation matched the saved predicted class for every one of the 20,224 test rows; the largest absolute change in any saved class probability was 0.000157, consistent with small numerical differences on the current machine.

| Fold | Test cycles | Accuracy | Macro-F1 | Test cells also in training |
| --- | ---: | ---: | ---: | ---: |
| 0 | 4,045 | 0.976761 | 0.966384 | 98 / 102 |
| 1 | 4,045 | 0.961928 | 0.946845 | 98 / 100 |
| 2 | 4,045 | 0.963659 | 0.948271 | 103 / 104 |
| 3 | 4,045 | 0.952781 | 0.932035 | 103 / 103 |
| 4 | 4,044 | 0.957962 | 0.937565 | 102 / 102 |
| **Five-fold mean** | **20,224** | **0.962618** | **0.946220** | — |

The re-evaluated mean macro-AUC was **0.99305127**, versus **0.99305133** in the historical `summary.json`. Accuracy and macro-F1 match that historical summary exactly. These three rounded values also equal the manuscript's reported 0.9626, 0.9462, and 0.9931, but numerical equality does not establish that this archived run generated the manuscript figures.

The saved splits overlap heavily by `matched_cell_id` between training and test; 4,040–4,045 test cycles per fold belong to cells also seen in training. This directly conflicts with the clean manuscript and Supplementary Note 3's statement that each cell belongs to only one subset per fold. The historical training/validation/test proportions are approximately 64:16:20, while the supplement says 70:10:20. These re-evaluated metrics therefore **must not be presented as verification of the manuscript's cell-disjoint protocol or independent-cell generalization**.

The historical `dense_field_m5` NPZ inputs also differ from the AMOTF NPZ files in the curated `Data_Process_Output/` archive. For the first CALCE cycle, the local historical charge NPZ has 113,383 nonzero tensor values, whereas the curated charge NPZ has 157; their SHA-256 hashes differ. The five-fold checkpoint result was obtained on the historical dense input set, **not** on the new Zenodo data archive. These historical metrics remain separate from the new cell-disjoint experiment below.

## New cell-disjoint experiment

Five new whole-cell folds were generated for all 20,225 cycles and independently verified to have zero cell-ID overlap, approximately 70:10:20 train/validation/test proportions, and exactly-once test coverage for every cycle and every cell. The archived overlapping split remains available only for provenance. The main training CLI now rejects overlapping splits by default. The [new-run record](CELL_DISJOINT_RERUN.md) gives per-fold counts, model provenance, the validation command, and the rerun status.

A public timm distribution of the DINOv3 ConvNeXt-Tiny LVD-1689M pretrained backbone was downloaded and checksum-verified. A fresh-model train/validation smoke test passed. A 50-epoch five-fold run was then started locally on the curated AMOTF inputs; the final results were not available when this note was updated. It must not be described as a reproduction of the historical 0.9626 / 0.9462 / 0.9931 values until the complete run and its scientific differences have been reviewed.
