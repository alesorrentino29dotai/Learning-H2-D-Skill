#!/bin/bash
# The rack task in Isaac Sim on rbsn-ws: a replay of recorded demonstrations, or a LoRA checkpoint
# served by its own policy server. Run on rbsn-ws, from a copy of this repository (isaac/ and src/):
#   isaac/eval_isaac.sh replay /work/demos_v6 [pi05_isaac.py arguments]
#   isaac/eval_isaac.sh policy lora_v6_lr1e-4 19999 [pi05_isaac.py arguments, e.g. --images mujoco --seed 1001]
#   ACTIONS=tactile_v7r isaac/eval_isaac.sh policy lora_v7r 19999 [...]
#   ACTIONS=tactile_v9 isaac/eval_isaac.sh policy lora_v9 29999 [...]      (rack labels and the rack's close-up)
#   ACTIONS=tactile_v12 isaac/eval_isaac.sh policy lora_v12 29999 --episodes 38 --seed 2000 --resume
#     v12: MuJoCo's physics and Isaac's RTX images of the robot's own cameras (pi05_isaac.py --physics mujoco),
#     the scenes drawn as the demonstrations' (round tubes, stiff contacts, the look of visual_rand.py)
#   ACTIONS=tactile_v13 isaac/eval_isaac.sh policy lora_v13 29999 [...]    (v12's, the hole marked by the software's ring)
#   ENVS="-e H2D_LOOK=rtx" isaac/eval_isaac.sh replay /work/demos_v11_late --physics mujoco --robot-cameras
#     the same loop on recorded demonstrations: no server
# Everything in containers of its own, removed at the end: the server `h2d_serve_isaac` on port 8001
# (never `h2d_serve`, another evaluation's), the client `h2d_isaac_<tag>`. It does not start while
# `h2d_lora` (a training) runs. The server takes XLA_FRACTION of the GPU's memory (default 0.35,
# 11 GB of 32: isaac/openpi.sh takes 0.9, which leaves Isaac's renderer no room).
# Out: $OUT (default <this copy's parent>/out/<tag>). Needs H2D_PYDEPS, see pi05_isaac.py.
set -u
MODE=$1; shift
WORK=${WORK:-/root/h2d/isaac_work}                      # mounted as /work: the robot's USD, demonstrations, checkpoints
HERE=$(cd "$(dirname "$0")/.." && pwd)                  # this copy of the repository, under $WORK
BASE=$(dirname "$HERE"); IN=/work${HERE#"$WORK"}; CACHE=$BASE/cache
JOBS=${JOBS:-3}; ACTIONS=${ACTIONS:-tactile_v6}; PORT=${PORT:-8001}; XLA_FRACTION=${XLA_FRACTION:-0.35}
# One Isaac Sim process takes 11 GB of RAM while it starts (1.3 GB of the GPU): 8 at a time ran the
# 62 GB workstation out of memory and its OOM killer took host processes. So: few JOBS, and a limit on the
# container's memory, so that too many processes kill each other and not the host's.
MEMORY=${MEMORY:-48g}
[ -n "$(docker ps -q -f name=h2d_lora)" ] && { echo "h2d_lora is running: no room on the GPU, nothing started"; exit 3; }
mkdir -p "$CACHE"/{main,computecache,data,kit} && chmod -R 777 "$CACHE" 2>/dev/null  # kit: 1.8 GB written at every start otherwise
isaac() {  # pi05_isaac.py in the Isaac Sim container, which runs as a user of its own: the results' directory is made for it
  mkdir -p "$WORK${1#/work}" && chown 1234:1234 "$WORK${1#/work}"
  docker run --rm --name "h2d_isaac_$TAG" --memory "$MEMORY" --memory-swap "$MEMORY" --gpus all -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N --network host \
    -v "$WORK":/work -v "$CACHE/main":/isaac-sim/.cache -v "$CACHE/computecache":/isaac-sim/.nv/ComputeCache \
    -v "$CACHE/data":/isaac-sim/.local/share/ov/data -v "$CACHE/kit":/isaac-sim/kit/cache -e H2D_PYDEPS=${H2D_PYDEPS:-/work${BASE#"$WORK"}/pydeps} \
    -e H2D_TMP=/work${BASE#"$WORK"}/out ${ENVS:-} \
    --entrypoint /isaac-sim/python.sh nvcr.io/nvidia/isaac-sim:6.0.1 "$IN/isaac/pi05_isaac.py" "$@"
}
case $MODE in
  replay)
    DEMOS=$1; shift; TAG=${TAG:-replay}; OUT=${OUT:-/work${BASE#"$WORK"}/out/$TAG}
    isaac "$OUT" --replay "$DEMOS" --actions position --jobs "$JOBS" "$@" ;;
  policy)
    EXP=$1; STEP=$2; shift 2; TAG=${TAG:-${EXP}_$STEP}; OUT=${OUT:-/work${BASE#"$WORK"}/out/$TAG}
    case $ACTIONS in
      tactile|tactile_v6|tactile_v7|tactile_v7r|tactile_v8) CLIENT="--actions position --tactile ${TACTILE:-on} --colors" ;;
      tactile_v9) CLIENT="--actions position --tactile ${TACTILE:-on} --colors --labels" ;;
      tactile_v12) CLIENT="--actions position --tactile ${TACTILE:-on} --colors --labels --round --rigid --visual --robot-cameras --physics mujoco"
        ENVS=${ENVS:--e H2D_LOOK=rtx -e H2D_SUBFRAMES=4} ;;
      tactile_v13) CLIENT="--actions position --tactile ${TACTILE:-on} --colors --labels --overlay --round --rigid --visual --robot-cameras --physics mujoco"
        ENVS=${ENVS:--e H2D_LOOK=rtx -e H2D_SUBFRAMES=4} ;;
      position) CLIENT="--actions position" ;;
      *) CLIENT="--actions velocity" ;;
    esac
    [ -n "$(docker ps -aq -f name=h2d_serve_isaac)" ] && { echo "h2d_serve_isaac exists already: another run of this script?"; exit 4; }
    trap 'docker rm -f h2d_serve_isaac >/dev/null 2>&1' EXIT
    # as isaac/openpi.sh, with this server's name, port and share of the GPU's memory
    docker run -d --rm --name h2d_serve_isaac --gpus all --shm-size 16g -p 127.0.0.1:$PORT:8000 \
      -v /root/h2d/openpi:/app -v /root/h2d/openpi_cache:/cache -v "$WORK":/work -e HF_LEROBOT_HOME=/work/lerobot \
      -e OPENPI_DATA_HOME=/cache -e PYTHONPATH=/app/src:/app/packages/openpi-client/src \
      -e XLA_PYTHON_CLIENT_MEM_FRACTION=$XLA_FRACTION -w /app openpi_server \
      /.venv/bin/python "$IN/isaac/h2d_openpi.py" serve --actions "$ACTIONS" --exp-name "$EXP" --step "$STEP" >/dev/null || exit 5
    until docker logs h2d_serve_isaac 2>&1 | grep -q 'server listening' || [ -z "$(docker ps -q -f name=h2d_serve_isaac)" ]; do sleep 5; done
    [ -n "$(docker ps -q -f name=h2d_serve_isaac)" ] || { echo "the policy server failed to start"; exit 5; }
    isaac "$OUT" --server ws://localhost:$PORT $CLIENT --jobs "$JOBS" --label "pi0.5 LoRA $EXP step $STEP, Isaac Sim" "$@" ;;
  *) echo "replay or policy"; exit 2 ;;
esac
