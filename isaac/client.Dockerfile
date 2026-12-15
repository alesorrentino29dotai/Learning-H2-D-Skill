# MuJoCo client of the pi0.5 evaluations (pi05_mujoco.py, holdout_error.py) for rbsn-ws, where nothing
# is installed on the host: the package versions of the local uv environment on 15 Dec 2026.
# Rendering is EGL on the NVIDIA driver (docker run --gpus all).
#   docker build -t h2d_client -f isaac/client.Dockerfile isaac
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgl1 libglvnd0 libgles2 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir mujoco==4.0.1 numpy==2.2.6 pillow==13.0.0 imageio==2.38.2 av==15.1.0 websockets==17.4 msgpack==1.2.4 gymnasium==1.4.0
ENV MUJOCO_GL=egl NVIDIA_DRIVER_CAPABILITIES=all PYTHONUNBUFFERED=1
