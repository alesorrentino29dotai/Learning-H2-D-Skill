#!/usr/bin/env bash
# Evaluates every checkpoint that a running training writes, saving head-camera videos.
# Runs next to the training on the same GPU (evaluation needs about 10 GB).
#
#   ./scripts/watch_checkpoints.sh outputs/pi05_h2d_expert [episodes]
set -uo pipefail

RUN_DIR="${1:?usage: watch_checkpoints.sh RUN_DIR [EPISODES]}"
EPISODES="${2:-3}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

while true; do
  for ckpt in "$RUN_DIR"/checkpoints/[0-9]*; do
    [ -f "$ckpt/pretrained_model/model.safetensors" ] || continue
    step="$(basename "$ckpt")"
    out="$RUN_DIR/eval/$step"
    [ -e "$out/result.txt" ] && continue
    sleep 20  # let the checkpoint finish writing
    mkdir -p "$out"
    uv run --extra lerobot python scripts/eval_policy.py --policy "$ckpt/pretrained_model" \
      --episodes "$EPISODES" --video-dir "$out" > "$out/log.txt" 2>&1
    grep -E "success rate|arm:" "$out/log.txt" > "$out/result.txt" || echo "evaluation failed" > "$out/result.txt"
    echo "step $step: $(head -1 "$out/result.txt")"
  done
  [ -e "$RUN_DIR/TRAINING_DONE" ] && [ -z "$(for c in "$RUN_DIR"/checkpoints/[0-9]*; do [ -e "$RUN_DIR/eval/$(basename "$c")/result.txt" ] || echo x; done)" ] && break
  sleep 30
done
