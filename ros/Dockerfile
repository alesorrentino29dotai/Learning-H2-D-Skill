# ROS 2 Jazzy with Nav2, slam_toolbox and the H2-D MuJoCo simulation, in one image.
#   docker build -f ros/Dockerfile -t h2d-ros .
FROM osrf/ros:jazzy-desktop-full

RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-slam-toolbox \
        ros-jazzy-pointcloud-to-laserscan ros-jazzy-tf-transformations \
        python3-pip libegl1 libgl1 libglvnd0 \
    && rm -rf /var/lib/apt/lists/*

# Tell the EGL loader about the NVIDIA driver that the container runtime mounts: without this
# file MuJoCo renders the cameras in software (about 70 ms instead of 1 ms per frame).
RUN mkdir -p /usr/share/glvnd/egl_vendor.d && printf '%s\n' \
    '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}' \
    > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

# The simulation runs on the system Python 3.12 of Ubuntu 24.04, next to rclpy.
COPY pyproject.toml README.md /opt/h2d/
COPY src /opt/h2d/src
COPY ros /opt/h2d/ros
RUN pip install --break-system-packages --no-cache-dir "mujoco>=4.0" "gymnasium>=1.0" "imageio>=2.34" \
    && pip install --break-system-packages --no-cache-dir --no-deps -e /opt/h2d

ENV MUJOCO_GL=egl \
    NVIDIA_DRIVER_CAPABILITIES=all
WORKDIR /opt/h2d
