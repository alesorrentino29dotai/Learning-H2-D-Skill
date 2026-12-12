#!/bin/bash
# h2d_openpi.py in the openpi_server image, on rbsn-ws (see isaac/README.md); extra docker args via $DOCKER_ARGS
exec docker run --rm --gpus all --shm-size 16g $DOCKER_ARGS -v /root/h2d/openpi:/app -v /root/h2d/openpi_cache:/cache \
  -v /root/h2d/isaac_work:/work -e HF_LEROBOT_HOME=/work/lerobot -e OPENPI_DATA_HOME=/cache \
  -e PYTHONPATH=/app/src:/app/packages/openpi-client/src -e XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  -w /app openpi_server /.venv/bin/python /work/isaac/h2d_openpi.py "$@"
