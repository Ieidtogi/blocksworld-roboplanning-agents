# shellcheck shell=bash
# Sourced by the repo's shell scripts, never run. Works natively and in the container.
# Prints nothing: run_robot_mcp.sh sources it, and stdout there is the MCP stream.
#
#   AGX_ROOT      the repo root
#   AGX_ARM_WS    the driver's colcon workspace: $AGX_ARM_WS, else ../agx_arm_ws next to the repo,
#                 else ~/agx_arm_ws. The image sets it.
#   AGX_VENV_ROS  the ROS Python venv: $AGX_VENV_ROS, else <repo>/.venv-ros. The image sets it, so a
#                 host .venv-ros in the mounted repo is never used inside the container.
#   AGX_VENV_CV   the OpenCV 5 venv for calib_intrinsics.py: $AGX_VENV_CV, else <repo>/.venv

AGX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -z "${AGX_ARM_WS:-}" ]; then
    # blocksworld: AGX_ROOT is sim/, so the workspace next to the repo is two folders up.
    for _agx_ws in "$AGX_ROOT/../agx_arm_ws" "$AGX_ROOT/../../agx_arm_ws" "$HOME/agx_arm_ws"; do
        if [ -d "$_agx_ws/src/agx_arm_ros" ] || [ -f "$_agx_ws/install/setup.bash" ]; then
            AGX_ARM_WS="$(cd "$_agx_ws" && pwd)"
            break
        fi
    done
    unset _agx_ws
fi
AGX_ARM_WS="${AGX_ARM_WS:-$(dirname "$AGX_ROOT")/agx_arm_ws}"

AGX_VENV_ROS="${AGX_VENV_ROS:-$AGX_ROOT/.venv-ros}"
AGX_VENV_CV="${AGX_VENV_CV:-$AGX_ROOT/.venv}"

export AGX_ROOT AGX_ARM_WS AGX_VENV_ROS AGX_VENV_CV
