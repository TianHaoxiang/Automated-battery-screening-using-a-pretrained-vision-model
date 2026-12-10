# Cell-disjoint five-fold rerun (10 December 2026)

The ordered `data/soh_classification_results_portable.csv` contains **20,225 cycle records from 121 cells**. The historical fixed split and five archived checkpoint splits share `matched_cell_id` values across training, validation, and test. The new files under `data/cell_disjoint_5fold/` assign each whole cell to one subset per fold, with each cell and each cycle in exactly one test fold across the five folds. The labels, SOH thresholds, input construction, model head, and source samples were not changed.

## New split verification

`Model_Codes/create_cell_disjoint_splits.py` reads the ordered labels CSV and uses mixed-integer group allocation to approach the manuscript's 7:1:2 row proportions while keeping cells intact. The included manifest records the CSV SHA-256. `python tools/check_cell_disjoint_splits.py` independently checks checksum, row coverage, class presence, within-fold cell separation, and exactly-once test coverage.

| Fold | Train cycles | Validation cycles | Test cycles | Train cells | Validation cells | Test cells | Shared cell IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 14,157 | 2,023 | 4,045 | 57 | 40 | 24 | 0 |
| 1 | 14,158 | 2,022 | 4,045 | 35 | 33 | 53 | 0 |
| 2 | 14,158 | 2,022 | 4,045 | 55 | 50 | 16 | 0 |
| 3 | 14,161 | 2,022 | 4,042 | 50 | 51 | 20 | 0 |
| 4 | 14,154 | 2,023 | 4,048 | 72 | 41 | 8 | 0 |

The largest cell has 2,961 cycles, including 1,972 class C cycles. Whole-cell isolation therefore causes a strong class imbalance in the fold that tests it; this is a property of the data, not a change to the classification labels. Report per-fold metrics and class counts alongside any five-fold average.

## Pretrained backbone and run

The official `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` Hugging Face repository returned HTTP 401, including through `hf-mirror.com`. The public [timm DINOv3 ConvNeXt-Tiny LVD-1689M model](https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m) was downloaded as a fresh pretrained backbone. Its `model.safetensors` SHA-256 is `a7637753a2e85d709d1a5474e13382d39e7bc581a35868b477585c970f36847f`, matching the model file's published checksum. Transformers 4.57.3 loads it as a `TimmWrapperModel` with a 768-feature output; one train step, backward pass, and validation step completed on the curated 120 × 120 × 8 paired AMOTF inputs. This is the same stated DINOv3 ConvNeXt-Tiny pretraining family distributed through timm, but identity with the gated Meta checkpoint has not been established byte for byte. No historical fine-tuned checkpoint initializes the new run.

The five-fold launcher `run_cell_disjoint_5fold.sh` uses 50 epochs, batch size 24, AdamW learning rate 5 × 10⁻⁴, weight decay 10⁻⁴, seed 42, and backbone learning-rate multiplier 0.1. It runs folds sequentially and keeps each fold's metrics and checkpoints in a separate output directory. The complete run was started locally on 10 December 2026; final per-fold and aggregate metrics should be added only after all five folds finish. The new run uses the curated sparse AMOTF NPZ set, whereas the historical checkpoints used the different `dense_field_m5` set. The resulting scores must be identified as a new experiment, not substituted for the manuscript's historical results.

```bash
export BATTERY_SOH_DINO_DATA_ROOT=/absolute/path/to/working-data-root
export DINO_MODEL_DIR=/absolute/path/to/pretrained-timm-dinov3-convnext-tiny
export RUNS_ROOT=/absolute/path/to/model-output
python tools/check_cell_disjoint_splits.py
bash run_cell_disjoint_5fold.sh
```

The main training CLI now rejects a cycle-level split when `matched_cell_id` is present and rejects any supplied split with cross-subset cell overlap. Its `--allow_cell_overlap` switch exists only for deliberate historical diagnostics. A manifest checksum check also prevents use of these indices after the ordered labels CSV is edited or reordered.
