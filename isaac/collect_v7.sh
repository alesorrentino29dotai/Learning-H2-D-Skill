#!/bin/bash
# v7 data on rbsn-ws, from ~/h2d/isaac_work (repo/ at the commit that holds dagger_demos.py):
#   1. takeovers of LoRA v6 step 19999 (dagger_demos.py), N clients on one policy server
#   2. demonstrations pushed on the way down to the cap (record_pinch_demos.py --push-grasp)
# An interrupted run goes on: dagger_demos.py skips the episodes already in episodes.jsonl.
#   N=12 EP=70 GRASP=300 setsid nohup bash collect_v7.sh > collect_v7.log 2>&1 &
cd ~/h2d/isaac_work || exit 1
N=${N:-12}; EP=${EP:-70}; GRASP=${GRASP:-300}
RUN="docker run --rm --gpus all --network host -v $HOME/h2d/isaac_work:/work -w /work/repo/isaac -e PYTHONPATH=/work/repo/isaac:/work/repo/src"
echo "start $(date '+%d %H:%M') repo $(git -C repo log --oneline -1)"

# the policy server; JAX takes 75 % of the GPU if not told: the clients' renderers need some
if ! docker ps --format '{{.Names}}' | grep -qx h2d_serve; then
  MEM_FRACTION=0.45 DOCKER_ARGS="-d --name h2d_serve -p 127.0.0.1:8000:8000" \
    bash isaac/openpi.sh serve --actions tactile_v6 --exp-name lora_v6_lr1e-4 --step 19999 > /dev/null
fi
until docker logs h2d_serve 2>&1 | grep -q "server listening"; do
  docker ps --format '{{.Names}}' | grep -qx h2d_serve || { echo "server died"; exit 1; }
  sleep 5
done

mkdir -p dagger_v7
for s in $(seq 0 $((N - 1))); do
  docker ps --format '{{.Names}}' | grep -qx h2d_dagger_$s && continue
  $RUN -d --name h2d_dagger_$s h2d_client sh -c \
    "python dagger_demos.py /work/dagger_v7/s$s --episodes $EP --seed $((5000 + s)) >> /work/dagger_v7/s$s.log 2>&1" > /dev/null
done
while docker ps --format '{{.Names}}' | grep -q '^h2d_dagger_[0-9]'; do sleep 30; done
for s in $(seq 0 $((N - 1))); do echo "dagger s$s $(tail -1 dagger_v7/s$s.log | cut -c1-80)"; done
echo "TAKEOVERS DONE $(date '+%d %H:%M')"
docker rm -f h2d_serve > /dev/null

$RUN --name h2d_rec_v7 h2d_client sh -c \
  "python record_pinch_demos.py /work/demos_v7_grasp --episodes $GRASP --workers 12 --seed 7 --push --push-late --push-grasp --colors" \
  > demos_v7_grasp.log 2>&1
echo "grasp $(tail -1 demos_v7_grasp.log | cut -c1-80)"
echo "COLLECT DONE $(date '+%d %H:%M')"
