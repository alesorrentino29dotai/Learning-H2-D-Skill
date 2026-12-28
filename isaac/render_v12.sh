#!/bin/bash
# v12 on rbsn-ws: v11's demonstrations (collect_v11.sh: demos_v11_late, demos_v11_grasp, MuJoCo's
# states) rendered again by Isaac Sim's RTX from the robot's own cameras, the head's and the right
# wrist's (render_isaac.py --robot-cameras: rack_task.HEAD_CAMERA, WRIST_CAMERA), with no rack
# close-up. Nothing is recorded again. From ~/h2d/isaac_work, sim2sim/REPO a copy of the repository's
# isaac/ and src/ (with isaac/build/h2d_dex5, the robot's URDF):
#   1. render: the first RENDER_LATE / RENDER_GRASP kept episodes of each, the same ones as v11's, JOBS
#      Isaac Sim processes, about 20 s and 56 MB an episode. Before each part it waits until its
#      images fit with KEEP GB to spare
#   2. CONVERT=1: h2d/rack_pinch_tac12 and its norm stats (the images are PNGs in the dataset: about
#      44 MB an episode), waiting for the room in the same way; the last 30 episodes of the late
#      part held out, as v11's
# An interrupted run goes on: the renderer skips the episodes it already wrote.
#   setsid -f bash sim2sim/repo_v12/isaac/render_v12.sh > render_v12.log 2>&1 < /dev/null
cd ~/h2d/isaac_work || exit 1
REPO=${REPO:-repo_v12}; RENDER_LATE=${RENDER_LATE:-500}; RENDER_GRASP=${RENDER_GRASP:-360}
JOBS=${JOBS:-4}; SUBFRAMES=${SUBFRAMES:-4}; KEEP=${KEEP:-15}
echo "start $(date '+%d %H:%M') $REPO"
grep -q -- --robot-cameras sim2sim/$REPO/isaac/render_isaac.py || { echo "sim2sim/$REPO/isaac/render_isaac.py has no --robot-cameras"; exit 1; }
[ -f sim2sim/$REPO/isaac/build/h2d_dex5/h2d_dex5.urdf ] || { echo "no sim2sim/$REPO/isaac/build/h2d_dex5"; exit 1; }

free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
wait_disk() {  # $1 GB; checks every 5 minutes, says so once
  [ "$(free_gb)" -ge "$1" ] && return
  echo "waiting for $1 GB free ($(free_gb) GB) $(date '+%d %H:%M')"
  until [ "$(free_gb)" -ge "$1" ]; do sleep 300; done
  echo "$(free_gb) GB free $(date '+%d %H:%M')"
}

CACHE=$PWD/sim2sim/cache
for part in late grasp; do
  [ $part = late ] && n=$RENDER_LATE || n=$RENDER_GRASP
  out=demos_v12_${part}_rtx
  todo=$((n - $(ls $out 2>/dev/null | grep -c '\.npz$')))
  wait_disk $((todo * 56 / 1000 + KEEP))
  echo "render $part $(date '+%d %H:%M')"
  mkdir -p $out && chown 1234:1234 $out  # Isaac Sim's container runs as its own user
  docker run --rm --name h2d_isaac_render_v12 --memory 56g --memory-swap 56g --gpus all -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N --network host \
    -v /root/h2d/isaac_work:/work -v "$CACHE/main":/isaac-sim/.cache -v "$CACHE/computecache":/isaac-sim/.nv/ComputeCache \
    -v "$CACHE/data":/isaac-sim/.local/share/ov/data -v "$CACHE/kit":/isaac-sim/kit/cache \
    -e H2D_PYDEPS=/work/sim2sim/pydeps -e H2D_TMP=/work/sim2sim/out -e H2D_LOOK=rtx -e H2D_SUBFRAMES=$SUBFRAMES \
    --entrypoint /isaac-sim/python.sh nvcr.io/nvidia/isaac-sim:6.0.1 /work/sim2sim/$REPO/isaac/render_isaac.py \
    /work/demos_v11_$part /work/$out --episodes $n --jobs $JOBS --robot-cameras > $out.log 2>&1
  echo "$part $(grep -a RESULT $out.log | cut -c1-200) $(date '+%d %H:%M')"
done
echo "RENDER DONE $(date '+%d %H:%M') $(du -sh demos_v12_late_rtx demos_v12_grasp_rtx | tr '\n' ' ')"

[ "${CONVERT:-0}" = 1 ] || exit 0
grep -q tactile_v12 isaac/h2d_openpi.py || { echo "isaac/h2d_openpi.py has no tactile_v12"; exit 1; }
wait_disk $(((RENDER_LATE + RENDER_GRASP) * 44 / 1000 + KEEP))
echo "convert $(date '+%d %H:%M')"
MEM_FRACTION=0.3 bash isaac/openpi.sh convert /work/demos_v12_late_rtx /work/demos_v12_grasp_rtx --actions tactile_v12 --holdout 30 \
  2>&1 | grep -viE "warn" | tail -8
echo "norm_stats $(date '+%d %H:%M')"
MEM_FRACTION=0.3 bash isaac/openpi.sh norm_stats --actions tactile_v12 2>&1 | grep -viE "warn" | tail -3
ls -la openpi_assets/pi05_h2d_rack_tac12_lora/h2d/rack_pinch_tac12/norm_stats.json || exit 1
echo "V12 DATA DONE $(date '+%d %H:%M') $(du -sh lerobot/h2d/rack_pinch_tac12 | cut -f1), $(free_gb) GB free"
