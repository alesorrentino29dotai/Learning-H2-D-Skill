#!/bin/bash
# v9 on rbsn-ws: the hole named by the rack's printed labels ("hole B7", no frame on it) and the rack
# close up as a third image (rack_task.RACK_VIEW). Data recorded anew with v7r's scripted recipe
# (record_pinch_demos.py --rand, pushed), no takeovers (they need a v9 policy), then the dataset, its
# norm stats and the training from pi05_base. From ~/h2d/isaac_work, REPO: a checkout that has
# record_pinch_demos.py --labels (repo/ by default):
#   1. demonstrations pushed with the tube in hand (--push-late), v7r's seed 27: the same scenes,
#      with labels; the first directory, its last 30 kept episodes held out
#   2. demonstrations pushed on the way down to the cap (--push-grasp), v7r's seed 17
#   3. convert 1-2 to h2d/rack_pinch_tac9 and its norm stats, once NEED_CONVERT GB are free
#   4. TRAIN=1: train lora_v9 for STEPS, once NEED_TRAIN GB are free (the data loader's cache of the
#      dataset, about its size, and up to 4 checkpoints of 8.9 GB), its whole log in audit/trainlogs/
# An interrupted run goes on: the recorders skip the episodes already in episodes.jsonl.
#   REPO=repo_v9 TRAIN=1 setsid -f bash repo_v9/isaac/collect_v9.sh > collect_v9.log 2>&1 < /dev/null
cd ~/h2d/isaac_work || exit 1
REPO=${REPO:-repo}; LATE=${LATE:-1000}; GRASP=${GRASP:-800}; WORKERS=${WORKERS:-18}
NEED_CONVERT=${NEED_CONVERT:-45}; NEED_TRAIN=${NEED_TRAIN:-75}
STEPS=${STEPS:-30000}; KEEP=${KEEP:-10000}; LR=${LR:-1e-4}
RUN="docker run --rm --gpus all -v $HOME/h2d/isaac_work:/work -w /work/$REPO/isaac -e PYTHONPATH=/work/$REPO/isaac:/work/$REPO/src"
echo "start $(date '+%d %H:%M') $REPO $(git -C $REPO log --oneline -1 2>/dev/null || echo '(a copy, no git)')"
grep -q -- '"--labels"' $REPO/isaac/record_pinch_demos.py || { echo "$REPO has no record_pinch_demos.py --labels"; exit 1; }
grep -q tactile_v9 isaac/h2d_openpi.py || { echo "isaac/h2d_openpi.py has no tactile_v9"; exit 1; }

free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
wait_disk() {  # $1 GB; checks every 5 minutes, says so once
  [ "$(free_gb)" -ge "$1" ] && return
  echo "waiting for $1 GB free ($(free_gb) GB) $(date '+%d %H:%M')"
  until [ "$(free_gb)" -ge "$1" ]; do sleep 300; done
  echo "$(free_gb) GB free $(date '+%d %H:%M')"
}

for part in late grasp; do
  if [ $part = late ]; then n=$LATE; seed=27; push="--push --push-late"; else n=$GRASP; seed=17; push="--push --push-late --push-grasp"; fi
  $RUN --name h2d_rec_v9 h2d_client sh -c \
    "python record_pinch_demos.py /work/demos_v9_$part --episodes $n --workers $WORKERS --seed $seed $push --colors --rand --labels" \
    > demos_v9_$part.log 2>&1
  echo "$part $(tail -1 demos_v9_$part.log | cut -c1-80) $(date '+%d %H:%M')"
done
echo "COLLECT DONE $(date '+%d %H:%M') $(du -sh demos_v9_late demos_v9_grasp | tr '\n' ' ')"

if [ ! -f openpi_assets/pi05_h2d_rack_tac9_lora/h2d/rack_pinch_tac9/norm_stats.json ]; then
  wait_disk $NEED_CONVERT
  echo "convert $(date '+%d %H:%M')"
  MEM_FRACTION=0.3 bash isaac/openpi.sh convert /work/demos_v9_late /work/demos_v9_grasp --actions tactile_v9 --holdout 30 \
    2>&1 | grep -viE "warn" | tail -8
  echo "norm_stats $(date '+%d %H:%M')"
  MEM_FRACTION=0.3 bash isaac/openpi.sh norm_stats --actions tactile_v9 2>&1 | grep -viE "warn" | tail -3
fi
ls -la openpi_assets/pi05_h2d_rack_tac9_lora/h2d/rack_pinch_tac9/norm_stats.json || exit 1
echo "V9 DATA DONE $(date '+%d %H:%M') $(du -sh lerobot/h2d/rack_pinch_tac9 | cut -f1), $(free_gb) GB free"

[ "${TRAIN:-0}" = 1 ] || exit 0
wait_disk $NEED_TRAIN
mkdir -p audit/trainlogs
DOCKER_ARGS="-d --name h2d_lora" bash isaac/openpi.sh train --actions tactile_v9 --exp-name lora_v9 \
  --steps $STEPS --keep $KEEP --lr $LR > /dev/null || { echo "train did not start"; exit 1; }
# the container is --rm: its log goes with it, so it is followed into a file from the start
setsid -f sh -c "docker logs -f h2d_lora > audit/trainlogs/lora_v9.raw 2>&1" < /dev/null
echo "TRAINING STARTED $(date '+%d %H:%M'): $STEPS steps, keep $KEEP, lr $LR, log audit/trainlogs/lora_v9.raw"
