#!/bin/bash
# v8 data on rbsn-ws: v7r's data + takeovers while the v7r policy carries the tube, then the dataset
# and its norm stats. No training. From ~/h2d/isaac_work, with repo/ at a commit that has
# dagger_demos.py --when carry:
#   1. takeovers of LoRA v7r step 19999 (dagger_demos.py --rand --when carry), N clients on one server
#   2. v7r's scripted demonstrations pushed with the tube in hand, recorded again if they are gone
#      (record_pinch_demos.py --push-late --rand, seed 27, as collect_v7r.sh)
#   3. convert v7r's demonstrations and takeovers and 1 to h2d/rack_pinch_tac8, and its norm stats
# An interrupted run goes on: both recorders skip the episodes already in episodes.jsonl.
#   DROP_V7R=1 setsid bash repo/isaac/collect_v8.sh > collect_v8.log 2>&1 < /dev/null &
cd ~/h2d/isaac_work || exit 1
# 4 of 24 kept in a test (10 taken over, 14 never lifted): ~17 %, so 3000 episodes for ~500
N=${N:-12}; EP=${EP:-250}; LATE=${LATE:-1000}
RUN="docker run --rm --gpus all --network host -v $HOME/h2d/isaac_work:/work -w /work/repo/isaac -e PYTHONPATH=/work/repo/isaac:/work/repo/src"
echo "start $(date '+%d %H:%M') repo $(git -C repo log --oneline -1)"
grep -q -- '"--when"' repo/isaac/dagger_demos.py || { echo "repo/ has no dagger_demos.py --when"; exit 1; }
for d in demos_v7r_grasp dagger_v7r; do test -d $d || { echo "no $d"; exit 1; }; done

if ! docker ps --format '{{.Names}}' | grep -qx h2d_serve; then
  MEM_FRACTION=0.45 DOCKER_ARGS="-d --name h2d_serve -p 127.0.0.1:8000:8000" \
    bash repo/isaac/openpi.sh serve --actions tactile_v7r --exp-name lora_v7r --step 19999 > /dev/null
fi
until docker logs h2d_serve 2>&1 | grep -q "server listening"; do
  docker ps --format '{{.Names}}' | grep -qx h2d_serve || { echo "server died"; exit 1; }
  sleep 5
done

mkdir -p dagger_v8
for s in $(seq 0 $((N - 1))); do
  docker ps --format '{{.Names}}' | grep -qx h2d_dagger_$s && continue
  # seeds of their own: 7000 + s (v7's takeovers used 5000 + s, v7r's 6000 + s, the evaluation 1000 ..)
  $RUN -d --name h2d_dagger_$s h2d_client sh -c \
    "python dagger_demos.py /work/dagger_v8/s$s --episodes $EP --seed $((7000 + s)) --rand --when carry >> /work/dagger_v8/s$s.log 2>&1" > /dev/null
done
while docker ps --format '{{.Names}}' | grep -q '^h2d_dagger_[0-9]'; do sleep 30; done
for s in $(seq 0 $((N - 1))); do echo "dagger s$s $(tail -1 dagger_v8/s$s.log | cut -c1-80)"; done
echo "TAKEOVERS DONE $(date '+%d %H:%M')"
docker rm -f h2d_serve > /dev/null

if [ ! -d demos_v7r_late ] || [ "$(ls demos_v7r_late | grep -c npz)" -lt 600 ]; then
  $RUN --name h2d_rec_v8 h2d_client sh -c \
    "python record_pinch_demos.py /work/demos_v7r_late --episodes $LATE --workers 12 --seed 27 --push --push-late --colors --rand" \
    > demos_v7r_late.log 2>&1
  echo "late $(tail -1 demos_v7r_late.log | cut -c1-80)"
fi
echo "COLLECT DONE $(date '+%d %H:%M')"

# the dataset takes ~35 GB: DROP_V7R=1 removes v7r's (lerobot/h2d/rack_pinch_tac7r, 29 GB; its
# checkpoints keep their norm stats, it can be converted again from the same demonstrations)
[ "${DROP_V7R:-0}" = 1 ] && rm -rf lerobot/h2d/rack_pinch_tac7r && echo "removed lerobot/h2d/rack_pinch_tac7r"
free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
[ "$free" -ge 45 ] || { echo "only ${free} GB free, no conversion"; exit 1; }
dirs="/work/demos_v7r_grasp /work/demos_v7r_late"
for s in $(seq 0 11); do dirs="$dirs /work/dagger_v7r/s$s"; done
for s in $(seq 0 $((N - 1))); do dirs="$dirs /work/dagger_v8/s$s"; done
echo "convert $(date '+%d %H:%M')"
MEM_FRACTION=0.3 bash repo/isaac/openpi.sh convert $dirs --actions tactile_v8 --holdout 30 2>&1 | grep -viE "warn" | tail -25
echo "norm_stats $(date '+%d %H:%M')"
MEM_FRACTION=0.3 bash repo/isaac/openpi.sh norm_stats --actions tactile_v8 2>&1 | grep -viE "warn" | tail -3
ls -la openpi_assets/pi05_h2d_rack_tac8_lora/h2d/rack_pinch_tac8/norm_stats.json
echo "V8 DATA DONE $(date '+%d %H:%M')"
