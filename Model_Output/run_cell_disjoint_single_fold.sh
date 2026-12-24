#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

: "${BATTERY_SOH_DINO_DATA_ROOT:?Set the working data root}"
: "${DINO_MODEL_DIR:?Set the local pretrained DINOv3 ConvNeXt-Tiny directory}"
: "${RUNS_ROOT:?Set the output directory}"
: "${LABELS_CSV:?Set the ordered labels CSV for this input set}"
: "${SPLIT_INDICES_JSON:?Set a cell-disjoint split JSON matching that CSV}"

python_bin="${DINO_PYTHON:-python}"
field_mode="${AMOTF_FIELD_MODE:-legacy}"
if [[ "$field_mode" != "legacy" && "$field_mode" != "dense_field_m5" && "$field_mode" != "scalar_span_log" ]]; then
  printf 'Unknown AMOTF_FIELD_MODE: %s\n' "$field_mode" >&2
  exit 2
fi
default_run_name="cell_disjoint_single_fold_original_settings"
if [[ "$field_mode" == "dense_field_m5" ]]; then
  default_run_name="cell_disjoint_single_fold_dense_field_m5"
fi
if [[ "$field_mode" == "scalar_span_log" ]]; then
  default_run_name="cell_disjoint_single_fold_scalar_span_log"
fi
run_name="${RUN_NAME:-$default_run_name}"

exec "$python_bin" Model_Output/Model_Codes/soh_dino_amotf_npz_soc_horizontal.py train \
  --labels_csv "$LABELS_CSV" --runs_root "$RUNS_ROOT" --run_name "$run_name" \
  --input_mode amotf_npz --field_mode "$field_mode" --split_indices_json "$SPLIT_INDICES_JSON" \
  --hf_model_id "$DINO_MODEL_DIR" --hf_local_only \
  --finetune_backbone --use_class_weights --backbone_lr_mult 0.1 \
  --epochs 50 --batch_size 24 --lr 5e-4 --weight_decay 1e-4 \
  --lr_scheduler cosine_warmup --lr_warmup_ratio 0.1 --lr_min 1e-6 \
  --grad_clip_norm 1.0 --npz_norm log1p_then_minmax \
  --seed 42 --num_workers 4 --npz_cache_mode none --log_interval_batches 50 \
  --save_last_mode every_epoch --best_checkpoint_mode immediate --artifact_mode full
