# syntax=docker/dockerfile:1
# Blocks World sim on ROS 2 Humble (Ubuntu 22.04), copied from agentic-agx-piper's docker/Dockerfile and trimmed to
# what the simulation needs.
# blocksworld: dropped the MoveIt, CAN and camera apt packages, the pyAgxArm driver SDK, the MCP / Anthropic venv
# (requirements-ros.lock) and the OpenCV 5 venv; the builder compiles only agx_arm_description (the arm's URDF and
# meshes, for kinematics.py and RViz). The repo is bind-mounted at run time, never copied in (see ../.dockerignore).

ARG ROS_IMAGE=ros:humble-ros-core-jammy@sha256:def377f78b58f925e26a2f1f082708d5efed8a602ed43f66449c73618df349a9
ARG AGX_ARM_ROS_COMMIT=286633e0d2edb038ee3a1047d9feb7f614a1c076

# ---- base: everything the runtime needs from apt, shared with the builder so the ABIs match.
FROM ${ROS_IMAGE} AS base
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ros-humble-geometry-msgs \
        ros-humble-launch-ros \
        ros-humble-robot-state-publisher \
        ros-humble-ros2launch \
        ros-humble-rviz-default-plugins \
        ros-humble-rviz2 \
        ros-humble-sensor-msgs \
        ros-humble-visualization-msgs \
        ros-humble-xacro \
        python3-numpy \
        python3-opencv \
        python3-pytest \
        python3-scipy \
        python3-yaml \
        procps \
        fonts-dejavu-core \
        libgl1-mesa-dri \
        libglx-mesa0 \
        novnc \
        openbox \
        python3-websockify \
        x11-utils \
        x11vnc \
        xterm \
        xvfb \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*.deb

# ---- builder: agx_arm_description from agx_arm_ros. Nothing here but its install tree reaches the final image.
FROM base AS builder
ARG AGX_ARM_ROS_COMMIT
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        git \
        python3-colcon-common-extensions \
        ros-humble-ament-cmake \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/agx/ws/src/agx_arm_ros
RUN git init -q . \
    && git remote add origin https://github.com/agilexrobotics/agx_arm_ros.git \
    && git fetch -q --depth 1 origin "${AGX_ARM_ROS_COMMIT}" \
    && git checkout -q FETCH_HEAD \
    && git submodule update -q --init --recursive --depth 1
WORKDIR /opt/agx/ws
RUN . /opt/ros/humble/setup.sh \
    && colcon build --event-handlers console_direct- \
        --packages-select agx_arm_description \
        --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF

# ---- runtime
FROM base AS runtime
ENV AGX_ARM_WS=/opt/agx/ws \
    AGX_IN_CONTAINER=1 \
    HOME=/home/agx \
    USER=agx \
    LOGNAME=agx \
    LANG=C.UTF-8 \
    LIBGL_ALWAYS_SOFTWARE=1 \
    QT_X11_NO_MITSHM=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY --from=builder /opt/agx/ws/install/ /opt/agx/ws/install/
COPY docker/entrypoint.sh /opt/agx/entrypoint.sh

# kinematics.py reads the URDFs from the workspace's src tree. They are also in install/, so link them.
# HOME is writable by whatever UID compose runs as. Interactive shells get ROS.
RUN mkdir -p /opt/agx/ws/src/agx_arm_ros/src/agx_arm_description \
    && ln -s /opt/agx/ws/install/agx_arm_description/share/agx_arm_description/agx_arm_urdf \
        /opt/agx/ws/src/agx_arm_ros/src/agx_arm_description/agx_arm_urdf \
    && mkdir -p /home/agx /workspace/blocksworld-roboplanning-agents \
    && chmod 1777 /home/agx \
    && chmod 755 /opt/agx/entrypoint.sh \
    && printf '%s\n' \
        'source /opt/ros/humble/setup.bash' \
        'source "$AGX_ARM_WS/install/setup.bash"' \
        'PS1="bw-sim:\w\$ "' >> /etc/bash.bashrc \
    && printf '%s\n' \
        '<!doctype html><meta charset="utf-8"><title>blocksworld sim</title>' \
        '<meta http-equiv="refresh" content="0; url=vnc.html?autoconnect=1&amp;resize=remote">' \
        > /usr/share/novnc/index.html

WORKDIR /workspace/blocksworld-roboplanning-agents
ENTRYPOINT ["/opt/agx/entrypoint.sh"]
CMD ["sleep", "infinity"]
