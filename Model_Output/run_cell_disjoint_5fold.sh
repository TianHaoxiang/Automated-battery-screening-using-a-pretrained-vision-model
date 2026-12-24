#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

: "${BATTERY_SOH_DINO_DATA_ROOT:?Set the parent directory containing Data/}"
: "${DINO_MODEL_DIR:?Set a local DINOv3 ConvNeXt-Tiny pretrained model directory}"
: "${RUNS_ROOT:?Set a directory for model output}"

python_bin="${DINO_PYTHON:-python}"
field_mode="${AMOTF_FIELD_MODE:-legacy}"
chan_proj="${CHAN_PROJ:-mlp}"
head_mode="${HEAD_MODE:-linear}"
if [[ "$field_mode" != "legacy" && "$field_mode" != "dense_field_m5" && "$field_mode" != "scalar_span_log" ]]; then
  printf 'Unknown AMOTF_FIELD_MODE: %s\n' "$field_mode" >&2
  exit 2
fi
if [[ "$chan_proj" != "mlp" && "$chan_proj" != "linear" && "$chan_proj" != "conv_sigmoid" ]]; then
  printf 'Unknown CHAN_PROJ: %s\n' "$chan_proj" >&2
  exit 2
fi
if [[ "$head_mode" != "linear" && "$head_mode" != "norm_dropout_linear" ]]; then
  printf 'Unknown HEAD_MODE: %s\n' "$head_mode" >&2
  exit 2
fi
default_run_prefix="cell_disjoint_5fold"
if [[ "$field_mode" == "dense_field_m5" ]]; then
  default_run_prefix="cell_disjoint_5fold_dense_field_m5"
fi
if [[ "$field_mode" == "scalar_span_log" ]]; then
  default_run_prefix="cell_disjoint_5fold_scalar_span_log"
fi
if [[ "$chan_proj" != "mlp" || "$head_mode" != "linear" ]]; then
  default_run_prefix="${default_run_prefix}_${chan_proj}_${head_mode}"
fi
run_prefix="${RUN_PREFIX:-$default_run_prefix}"
labels_csv="${LABELS_CSV:-Data_Process_Output/data/soh_classification_results_portable.csv}"
splits_dir="${SPLITS_DIR:-Model_Output/data/cell_disjoint_5fold}"

if [[ -n "${LABELS_CSV:-}" ]]; then
  "$python_bin" Model_Output/tools/check_cell_disjoint_splits.py \
    --splits_dir "$splits_dir" --alternate-labels-csv "$labels_csv"
else
  "$python_bin" Model_Output/tools/check_cell_disjoint_splits.py --splits_dir "$splits_dir"
fi

for fold in 0 1 2 3 4; do
  run_name="${run_prefix}_fold_${fold}"
  summary="${RUNS_ROOT}/${run_name}/amotf_npz/summary.json"
  if [[ -s "$summary" ]]; then
    printf 'Fold %s already has a summary: %s\n' "$fold" "$summary"
    continue
  fi
  printf 'Starting cell-disjoint fold %s\n' "$fold"
  "$python_bin" Model_Output/Model_Codes/soh_dino_amotf_npz_soc_horizontal.py train \
    --labels_csv "$labels_csv" \
    --runs_root "$RUNS_ROOT" \
    --run_name "$run_name" \
    --input_mode amotf_npz \
    --field_mode "$field_mode" \
    --chan_proj "$chan_proj" --head_mode "$head_mode" \
    --split_indices_json "${splits_dir}/fold_${fold}/split_indices.json" \
    --hf_model_id "$DINO_MODEL_DIR" --hf_local_only \
    --finetune_backbone --use_class_weights --backbone_lr_mult 0.1 \
    --epochs 50 --batch_size 24 --lr 5e-4 --weight_decay 1e-4 \
    --lr_scheduler cosine_warmup --lr_warmup_ratio 0.1 --lr_min 1e-6 \
    --grad_clip_norm 1.0 --npz_norm log1p_then_minmax \
    --seed 42 --num_workers 4 --npz_cache_mode none \
    --log_interval_batches 50 \
    --save_last_mode "${SAVE_LAST_MODE:-every_epoch}" \
    --best_checkpoint_mode immediate --artifact_mode full
done
