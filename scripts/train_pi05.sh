#!/usr/bin/env bash
# Fine-tunes pi0.5 on the H2-D dataset. Meant for the RTX 5090 box (32 GB), not for an 8 GB GPU.
#
#   MODE=expert  (default) freezes the vision-language model, trains the action expert only
#   MODE=lora    trains LoRA adapters instead
#
# Measured on an RTX 5090 with MODE=expert and batch size 4: about 13 GB and 1.9 steps/s.
# MODE=lora has not been run yet.
set -euo pipefail

MODE="${MODE:-expert}"
DATASET_ROOT="${DATASET_ROOT:-data/h2d_pick_place}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/pi05_h2d_${MODE}}"
BATCH_SIZE="${BATCH_SIZE:-4}"
STEPS="${STEPS:-20000}"
SAVE_FREQ="${SAVE_FREQ:-2500}"

case "$MODE" in
  expert) mode_args=(--policy.train_expert_only=true) ;;
  lora)   mode_args=(--policy.train_expert_only=false --peft.method_type=LORA --peft.r=16) ;;
  *) echo "MODE must be 'expert' or 'lora'" >&2; exit 1 ;;
esac

exec uv run --extra lerobot lerobot-train \
  --dataset.repo_id=local/h2d_pick_place \
  --dataset.root="$DATASET_ROOT" \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.push_to_hub=false \
  "${mode_args[@]}" \
  --batch_size="$BATCH_SIZE" \
  --steps="$STEPS" \
  --save_freq="$SAVE_FREQ" \
  --log_freq=100 \
  --output_dir="$OUTPUT_DIR" \
  "$@"
