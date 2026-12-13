#!/usr/bin/env bash
# Open RViz on the simulation (robot model, objects, gripper camera). Then run a sim script with
# --viz (or AGX_PIPER_SIM_VIZ=1) to drive it. Localhost only; every topic is under /sim/.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/agx_paths.sh"
source /opt/ros/humble/setup.bash
source "$AGX_ARM_WS/install/setup.bash"
export ROS_LOCALHOST_ONLY="${AGX_VIZ_LOCALHOST_ONLY:-1}"
# On the container's noVNC display RViz is all the GUI's 3D view shows, so open it full screen: just the 3D view.
# AGX_VIZ_FULLSCREEN=1 or 0 overrides that.
fullscreen=0
if [ -n "${AGX_IN_CONTAINER:-}" ] && [ "${AGX_DISPLAY:-novnc}" = novnc ]; then fullscreen=1; fi
if [ "${AGX_VIZ_FULLSCREEN:-$fullscreen}" = 1 ]; then
    python3 "$AGX_ROOT/scripts/rviz_fullscreen.py" &
fi
exec ros2 launch "$AGX_ROOT/launch/sim_viz.launch.py" "$@"
