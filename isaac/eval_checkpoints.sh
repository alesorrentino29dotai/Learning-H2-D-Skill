#!/bin/bash
# Evaluates every checkpoint of a LoRA run (h2d_openpi.py) with pi05_mujoco.py, on the same
# 52 episodes as the zero-shot baseline (4 clients x 13, spec seeds 1000..1003).
#   isaac/eval_checkpoints.sh lora_v1 [step ...]      (from the repo root, rbsn-ws reachable as rbsn-ws)
#   ACTIONS=position OPEN_LOOP=8 isaac/eval_checkpoints.sh lora_v4    (joint position run, h2d_openpi.py)
#   ACTIONS=tactile [TACTILE=off] isaac/eval_checkpoints.sh lora_v5     (+ touch in the state; off: zeros sent)
#   ACTIONS=tactile_v6 isaac/eval_checkpoints.sh lora_v6                (same, demonstrations pushed with the tube in hand)
#   ACTIONS=tactile_v7 isaac/eval_checkpoints.sh lora_v7                (same, + pushed near the cap and started from the v6 policy's states)
#   ACTIONS=tactile_v7r isaac/eval_checkpoints.sh lora_v7r              (same, recorded with domain randomization: domain_rand.py)
#   ACTIONS=tactile_v8 isaac/eval_checkpoints.sh lora_v8                (same, + takeovers while the v7r policy carries the tube)
#   ACTIONS=tactile_v9 isaac/eval_checkpoints.sh lora_v9                (hole named by the rack's labels, + the rack close up)
#   ACTIONS=tactile_v10 isaac/eval_checkpoints.sh lora_v10              (hole marked by the software's ring, not named: hole_marker.py)
# For each step: policy server on rbsn-ws, SSH tunnel, 4 clients, server stopped.
# Results in isaac/build/eval_<exp>_<step>/s<k>/results.json.
#   ON_SERVER=1 HOLDOUT=/work/demos_v6 isaac/eval_checkpoints.sh ...    run on rbsn-ws itself, from the
# repository cloned at ~/h2d/isaac_work/repo: no SSH and no tunnel, the clients in the h2d_client
# image (isaac/client.Dockerfile). The 300 kB of images per request then stay on that machine.
set -u
EXP=$1; shift
ACTIONS=${ACTIONS:-velocity}; OPEN_LOOP=${OPEN_LOOP:-8}
# EPISODES per client (4 clients) and SEED of the first: 13 / 1000 select checkpoints; the final
# test set, used once, e.g. EPISODES=38 SEED=2000 (152 episodes never used to choose)
EPISODES=${EPISODES:-13}; SEED=${SEED:-1000}; TAG=$([ "$SEED" = 1000 ] || echo _test$SEED)
# VIDEOS: episodes filmed per client (default: all of them, ~1.7 MB each)
VIDEOS=${VIDEOS:-$EPISODES}
# OVERVIEW: also film the robot's whole upper body, episode_<n>_overview.mp4 (~0.4 MB each); 0: do not
OVERVIEW=${OVERVIEW:-1}
# HOLDOUT: a demonstrations directory (from isaac/): also holdout_error.py on the episodes listed in
# HOLDOUT_INDICES, the ones h2d_openpi.py convert --holdout kept out of the training set
HOLDOUT=${HOLDOUT:-}
TACTILE=${TACTILE:-on}  # tactile runs: on, or off (zeros: does the policy use touch?)
SPARSE=${SPARSE:-}  # SPARSE=1: the same episodes in a rack empty but for the target and the distractors
ROUND=${ROUND:-}  # ROUND=1: the same episodes with round-bottomed tubes (labware.tube), results in eval_..._round
if [ -n "${ON_SERVER:-}" ]; then
  remote() { (cd ~ && bash -c "$1"); }
  R=${REPO:-repo}  # the checkout under ~/h2d/isaac_work the clients run from: the one this script is in
  PY="docker run --rm --gpus all --network host -v $HOME/h2d/isaac_work:/work -w /work/$R/isaac -e PYTHONPATH=/work/$R/isaac:/work/$R/src h2d_client python"
else
  remote() { ssh rbsn-ws "$1"; }
  PY="uv run --extra pi --extra robotskills python"
fi
case $ACTIONS in
  position) CONFIG=pi05_h2d_rack_pos_lora; CLIENT="--actions position" ;;
  tactile) CONFIG=pi05_h2d_rack_tac_lora; CLIENT="--actions position --tactile $TACTILE --colors" ;;
  tactile_v6) CONFIG=pi05_h2d_rack_tac6_lora; CLIENT="--actions position --tactile $TACTILE --colors" ;;
  tactile_v7) CONFIG=pi05_h2d_rack_tac7_lora; CLIENT="--actions position --tactile $TACTILE --colors" ;;
  tactile_v7r) CONFIG=pi05_h2d_rack_tac7r_lora; CLIENT="--actions position --tactile $TACTILE --colors" ;;
  tactile_v8) CONFIG=pi05_h2d_rack_tac8_lora; CLIENT="--actions position --tactile $TACTILE --colors" ;;
  tactile_v9) CONFIG=pi05_h2d_rack_tac9_lora; CLIENT="--actions position --tactile $TACTILE --colors --labels" ;;
  tactile_v10) CONFIG=pi05_h2d_rack_tac10_lora; CLIENT="--actions position --tactile $TACTILE --colors --labels --overlay"; HOLDOUT_ARGS="--overlay" ;;
  *) CONFIG=pi05_h2d_rack_lora; CLIENT="--actions velocity" ;;
esac
[ -n "$SPARSE" ] && CLIENT="$CLIENT --sparse"
[ -n "$ROUND" ] && CLIENT="$CLIENT --round"
[ "$OVERVIEW" = 1 ] && CLIENT="$CLIENT --overview"
CKPT=h2d/isaac_work/openpi_checkpoints/$CONFIG/$EXP
STEPS=${*:-$(remote "ls $CKPT" | grep -E '^[0-9]+$' | sort -n)}
cd "$(dirname "$0")"
for step in $STEPS; do
  out=build/eval_${EXP}_$step$([ "$OPEN_LOOP" = 8 ] || echo _ol$OPEN_LOOP)$([[ $ACTIONS == tactile* ]] && [ "$TACTILE" = off ] && echo _notouch)$([ -n "$SPARSE" ] && echo _sparse)$([ -n "$ROUND" ] && echo _round)$TAG
  [ -f $out/summary.json ] && { echo "$step done already"; continue; }
  remote "docker rm -f h2d_serve >/dev/null 2>&1; cd ~/h2d/isaac_work && \
    DOCKER_ARGS='-d --name h2d_serve -p 127.0.0.1:8000:8000' isaac/openpi.sh serve --actions $ACTIONS --exp-name $EXP --step $step >/dev/null"
  until remote "docker logs h2d_serve 2>&1 | grep -q 'server listening' || ! docker ps -q -f name=h2d_serve | grep -q ."; do sleep 10; done
  remote "docker ps -q -f name=h2d_serve | grep -q ." || { echo "$step: server failed"; remote "docker logs h2d_serve 2>&1 | tail -5"; continue; }
  tunnel=
  [ -n "${ON_SERVER:-}" ] || { ssh -N -L 8000:localhost:8000 rbsn-ws 2> $out.tunnel.log & tunnel=$!; }
  for _ in $(seq 30); do (exec 3<>/dev/tcp/127.0.0.1/8000) 2>/dev/null && break; sleep 2; done  # the tunnel can take a while
  (exec 3<>/dev/tcp/127.0.0.1/8000) 2>/dev/null || { echo "$step: port 8000 failed: $(tail -1 $out.tunnel.log 2>/dev/null)"; [ -n "$tunnel" ] && kill $tunnel; remote "docker rm -f h2d_serve >/dev/null"; continue; }
  for s in 0 1 2 3; do
    PYTHONPATH=. $PY pi05_mujoco.py $out/s$s --episodes $EPISODES --seed $((SEED + s)) \
      $CLIENT --open-loop $OPEN_LOOP --label "pi0.5 LoRA $EXP step $step" --videos $VIDEOS > $out.s$s.log 2>&1 &
  done
  wait $(jobs -p | grep -v "^$tunnel$")
  if [ -n "$HOLDOUT" ] && [[ $ACTIONS == tactile* ]]; then  # the same server on the demonstrations kept out of training
    PYTHONPATH=. $PY holdout_error.py $HOLDOUT $out/holdout.json \
      --indices ${HOLDOUT_INDICES:-build/holdout_tac6.json} ${HOLDOUT_ARGS:-} 2> $out.holdout.log || echo "$step: holdout failed"
  fi
  [ -n "$tunnel" ] && kill $tunnel
  remote "docker rm -f h2d_serve >/dev/null"
  python3 - "$out" "$step" <<'EOF'
import glob, json, sys
rs = [r for f in sorted(glob.glob(f"{sys.argv[1]}/s*/results.json")) for r in json.load(open(f))["results"]]
n = len(rs)
if not n:  # no client finished: nothing to summarise, and the step stays to be done
    sys.exit(f"{sys.argv[2]}: failed, no episodes (see {sys.argv[1]}.s*.log)")
s = {"step": int(sys.argv[2]), "episodes": n, "success": sum(r["success"] for r in rs), "in_hole": sum(r["in_hole"] for r in rs),
     "picked": sum(r["picked"] for r in rs), "clean": sum(not r["touched_others"] for r in rs)}
near = sorted(r["nearest_cap_mm"] for r in rs if "nearest_cap_mm" in r)
if near:  # closest the pinch point came to the target cap: median, and episodes within 1 cm
    s |= {"nearest_cap_mm_median": near[len(near) // 2], "within_10mm": sum(d <= 10 for d in near)}
if any("seated_cell" in r for r in rs):  # taken out and left standing in a hole that is not the marked one
    s["other_hole"] = sum(r.get("seated_cell") not in (None, r["spec"]["hole"], r["spec"]["pick"]) for r in rs)
json.dump(s, open(f"{sys.argv[1]}/summary.json", "w"))
print("RESULT " + json.dumps(s), flush=True)
EOF
done
