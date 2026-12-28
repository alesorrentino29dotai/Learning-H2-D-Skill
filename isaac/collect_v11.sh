#!/bin/bash
# v11 on rbsn-ws: a dataset for the real robot made of rendered images only. v9's task (the hole named
# by the rack's printed labels, the rack close up as a third image) and v7r's scripted recipe, with:
# round-bottomed tubes (--round), stiff tube / rack contacts (--rigid), the cameras' poses, the table's
# height and the scene's look drawn per episode (--visual, visual_rand.py). The physics is MuJoCo's,
# recorded without images (--no-images: MuJoCo's whole state per frame); the images are Isaac Sim's,
# RTX, of those states (render_isaac.py, H2D_LOOK=rtx). From ~/h2d/isaac_work, REPO: a copy of the
# repository's isaac/ and src/ for the recorder (h2d_client image), sim2sim/REPO the same for Isaac Sim:
#   1. record: demonstrations pushed with the tube in hand (seed 27) and on the way down to the cap
#      (seed 17), as v9's; CPU only, minutes
#   2. render (not with RENDER=0): the first RENDER_LATE / RENDER_GRASP kept episodes of each, JOBS
#      Isaac Sim processes, about 24 s and 62 MB an episode: it waits for NEED_RENDER GB free
#   3. CONVERT=1: h2d/rack_pinch_tac11 and its norm stats, once NEED_CONVERT GB are free (the images
#      are PNGs in the dataset: about 60 MB an episode)
# An interrupted run goes on: recorder and renderer skip the episodes they already wrote.
#   REPO=repo_v11 setsid -f bash repo_v11/isaac/collect_v11.sh > collect_v11.log 2>&1 < /dev/null
cd ~/h2d/isaac_work || exit 1
REPO=${REPO:-repo_v11}; LATE=${LATE:-1000}; GRASP=${GRASP:-800}; WORKERS=${WORKERS:-18}
RENDER_LATE=${RENDER_LATE:-700}; RENDER_GRASP=${RENDER_GRASP:-500}; JOBS=${JOBS:-4}; SUBFRAMES=${SUBFRAMES:-4}
NEED_RENDER=${NEED_RENDER:-95}; NEED_CONVERT=${NEED_CONVERT:-75}
echo "start $(date '+%d %H:%M') $REPO"
for f in $REPO/isaac/visual_rand.py sim2sim/$REPO/isaac/render_isaac.py; do [ -f $f ] || { echo "no $f"; exit 1; }; done

free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
wait_disk() {  # $1 GB; checks every 5 minutes, says so once
  [ "$(free_gb)" -ge "$1" ] && return
  echo "waiting for $1 GB free ($(free_gb) GB) $(date '+%d %H:%M')"
  until [ "$(free_gb)" -ge "$1" ]; do sleep 300; done
  echo "$(free_gb) GB free $(date '+%d %H:%M')"
}

for part in late grasp; do
  if [ $part = late ]; then n=$LATE; seed=27; push="--push --push-late"; else n=$GRASP; seed=17; push="--push --push-late --push-grasp"; fi
  docker run --rm --gpus all --name h2d_rec_v11 -v $HOME/h2d/isaac_work:/work -w /work/$REPO/isaac \
    -e PYTHONPATH=/work/$REPO/isaac:/work/$REPO/src h2d_client sh -c \
    "python record_pinch_demos.py /work/demos_v11_$part --episodes $n --workers $WORKERS --seed $seed $push --colors --rand --labels --round --rigid --visual --no-images" \
    > demos_v11_$part.log 2>&1
  echo "$part $(tail -1 demos_v11_$part.log | cut -c1-80) $(date '+%d %H:%M')"
done
echo "RECORD DONE $(date '+%d %H:%M') $(du -sh demos_v11_late demos_v11_grasp | tr '\n' ' ')"

[ "${RENDER:-1}" = 1 ] || exit 0
wait_disk $NEED_RENDER
CACHE=$PWD/sim2sim/cache
for part in late grasp; do
  [ $part = late ] && n=$RENDER_LATE || n=$RENDER_GRASP
  echo "render $part $(date '+%d %H:%M')"
  mkdir -p demos_v11_${part}_rtx && chown 1234:1234 demos_v11_${part}_rtx  # Isaac Sim's container runs as its own user
  docker run --rm --name h2d_isaac_render_v11 --memory 56g --memory-swap 56g --gpus all -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N --network host \
    -v /root/h2d/isaac_work:/work -v "$CACHE/main":/isaac-sim/.cache -v "$CACHE/computecache":/isaac-sim/.nv/ComputeCache \
    -v "$CACHE/data":/isaac-sim/.local/share/ov/data -v "$CACHE/kit":/isaac-sim/kit/cache \
    -e H2D_PYDEPS=/work/sim2sim/pydeps -e H2D_TMP=/work/sim2sim/out -e H2D_LOOK=rtx -e H2D_SUBFRAMES=$SUBFRAMES \
    --entrypoint /isaac-sim/python.sh nvcr.io/nvidia/isaac-sim:6.0.1 /work/sim2sim/$REPO/isaac/render_isaac.py \
    /work/demos_v11_$part /work/demos_v11_${part}_rtx --episodes $n --jobs $JOBS > demos_v11_${part}_rtx.log 2>&1
  echo "$part $(grep -a RESULT demos_v11_${part}_rtx.log | cut -c1-200) $(date '+%d %H:%M')"
done
echo "RENDER DONE $(date '+%d %H:%M') $(du -sh demos_v11_late_rtx demos_v11_grasp_rtx | tr '\n' ' ')"

[ "${CONVERT:-0}" = 1 ] || exit 0
grep -q tactile_v11 isaac/h2d_openpi.py || { echo "isaac/h2d_openpi.py has no tactile_v11"; exit 1; }
wait_disk $NEED_CONVERT
echo "convert $(date '+%d %H:%M')"
MEM_FRACTION=0.3 bash isaac/openpi.sh convert /work/demos_v11_late_rtx /work/demos_v11_grasp_rtx --actions tactile_v11 --holdout 30 \
  2>&1 | grep -viE "warn" | tail -8
echo "norm_stats $(date '+%d %H:%M')"
MEM_FRACTION=0.3 bash isaac/openpi.sh norm_stats --actions tactile_v11 2>&1 | grep -viE "warn" | tail -3
ls -la openpi_assets/pi05_h2d_rack_tac11_lora/h2d/rack_pinch_tac11/norm_stats.json || exit 1
echo "V11 DATA DONE $(date '+%d %H:%M') $(du -sh lerobot/h2d/rack_pinch_tac11 | cut -f1), $(free_gb) GB free"
