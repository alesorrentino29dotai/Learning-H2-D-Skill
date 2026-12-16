#!/bin/bash
# v7r data on rbsn-ws: v7's recipe (collect_v7.sh) with domain randomization (domain_rand.py, --rand),
# then the dataset and its norm stats (as post_v7.sh). No training. From ~/h2d/isaac_work, with
# repo/ at a commit that holds domain_rand.py:
#   1. takeovers of LoRA v6 step 19999 (dagger_demos.py --rand), N clients on one policy server
#   2. demonstrations pushed on the way down to the cap (record_pinch_demos.py --push-grasp --rand)
#   3. demonstrations pushed with the tube in hand, v6's recipe (record_pinch_demos.py --push-late --rand)
#   4. convert 1-3 to h2d/rack_pinch_tac7r, and its norm stats. All randomized: 3 takes the place of
#      v6's demonstrations, and the nominal physics lies within the ranges (V6=1 adds demos_v6 as well)
# An interrupted run goes on: both recorders skip the episodes already in episodes.jsonl.
#   setsid nohup bash repo/isaac/collect_v7r.sh > collect_v7r.log 2>&1 &
cd ~/h2d/isaac_work || exit 1
# about half of the randomized scripted episodes are kept (33 of 40 without, 20 of 40 with, locally): twice v7's counts
N=${N:-12}; EP=${EP:-70}; GRASP=${GRASP:-600}; LATE=${LATE:-1000}
RUN="docker run --rm --gpus all --network host -v $HOME/h2d/isaac_work:/work -w /work/repo/isaac -e PYTHONPATH=/work/repo/isaac:/work/repo/src"
echo "start $(date '+%d %H:%M') repo $(git -C repo log --oneline -1)"
test -f repo/isaac/domain_rand.py || { echo "repo/ has no domain_rand.py"; exit 1; }

if ! docker ps --format '{{.Names}}' | grep -qx h2d_serve; then
  MEM_FRACTION=0.45 DOCKER_ARGS="-d --name h2d_serve -p 127.0.0.1:8000:8000" \
    bash repo/isaac/openpi.sh serve --actions tactile_v6 --exp-name lora_v6_lr1e-4 --step 19999 > /dev/null
fi
until docker logs h2d_serve 2>&1 | grep -q "server listening"; do
  docker ps --format '{{.Names}}' | grep -qx h2d_serve || { echo "server died"; exit 1; }
  sleep 5
done

mkdir -p dagger_v7r
for s in $(seq 0 $((N - 1))); do
  docker ps --format '{{.Names}}' | grep -qx h2d_dagger_$s && continue
  # seeds of their own: 6000 + s (v7's takeovers used 5000 + s, the evaluation 1000 ..)
  $RUN -d --name h2d_dagger_$s h2d_client sh -c \
    "python dagger_demos.py /work/dagger_v7r/s$s --episodes $EP --seed $((6000 + s)) --rand >> /work/dagger_v7r/s$s.log 2>&1" > /dev/null
done
while docker ps --format '{{.Names}}' | grep -q '^h2d_dagger_[0-9]'; do sleep 30; done
for s in $(seq 0 $((N - 1))); do echo "dagger s$s $(tail -1 dagger_v7r/s$s.log | cut -c1-80)"; done
echo "TAKEOVERS DONE $(date '+%d %H:%M')"
docker rm -f h2d_serve > /dev/null

$RUN --name h2d_rec_v7r h2d_client sh -c \
  "python record_pinch_demos.py /work/demos_v7r_grasp --episodes $GRASP --workers 12 --seed 17 --push --push-late --push-grasp --colors --rand" \
  > demos_v7r_grasp.log 2>&1
echo "grasp $(tail -1 demos_v7r_grasp.log | cut -c1-80)"
$RUN --name h2d_rec_v7r h2d_client sh -c \
  "python record_pinch_demos.py /work/demos_v7r_late --episodes $LATE --workers 12 --seed 27 --push --push-late --colors --rand" \
  > demos_v7r_late.log 2>&1
echo "late $(tail -1 demos_v7r_late.log | cut -c1-80)"
echo "COLLECT DONE $(date '+%d %H:%M')"

dirs="/work/demos_v7r_grasp /work/demos_v7r_late"
[ "${V6:-0}" = 1 ] && dirs="/work/demos_v6 $dirs"
for s in $(seq 0 $((N - 1))); do dirs="$dirs /work/dagger_v7r/s$s"; done
echo "convert $(date '+%d %H:%M')"
MEM_FRACTION=0.3 bash repo/isaac/openpi.sh convert $dirs --actions tactile_v7r --holdout 30 2>&1 | grep -viE "warn" | tail -25
echo "norm_stats $(date '+%d %H:%M')"
MEM_FRACTION=0.3 bash repo/isaac/openpi.sh norm_stats --actions tactile_v7r 2>&1 | grep -viE "warn" | tail -3
ls -la openpi_assets/pi05_h2d_rack_tac7r_lora/h2d/rack_pinch_tac7r/norm_stats.json
echo "V7R DATA DONE $(date '+%d %H:%M')"
