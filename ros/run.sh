#!/usr/bin/env bash
# Builds the ROS 2 image and starts simulation, SLAM, Nav2 and RViz in it.
#   ./ros/run.sh            # room layout 0
#   ./ros/run.sh seed:=3    # another room; any `ros2 launch` argument works
# Needs Docker with the NVIDIA runtime (MuJoCo renders the cameras on the GPU) and a display.
set -euo pipefail
cd "$(dirname "$0")/.."

docker build -q -f ros/Dockerfile -t h2d-ros . > /dev/null

x11_args=()
if [ -n "${DISPLAY:-}" ]; then
  x11_args=(-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix:ro)
  if [ -n "${XAUTHORITY:-}" ] && [ -f "$XAUTHORITY" ]; then
    x11_args+=(-e XAUTHORITY=/tmp/.Xauthority -v "$XAUTHORITY:/tmp/.Xauthority:ro")
  fi
fi

exec docker run --rm -it --gpus all --net host --ipc host \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e ROS_LOG_DIR=/tmp/ros_log \
  -w /tmp "${x11_args[@]}" \
  -v "$PWD/ros:/opt/h2d/ros:ro" \
  h2d-ros ros2 launch /opt/h2d/ros/launch/h2d_nav.launch.py "$@"
