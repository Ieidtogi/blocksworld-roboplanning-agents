"""Blocks World on the simulated AgileX PiPER. sim/piper/ is copied from agentic-agx-piper (see CODE_NOTES.md).

The blocksworld package never imports this one.
"""
import os
from pathlib import Path

# kinematics.py finds the arm's URDF through AGX_ARM_WS (the AgileX driver workspace). Default: the agx_arm_ws
# folder next to this repo, where sim/scripts/agx_paths.sh also looks. The Docker image sets its own.
os.environ.setdefault("AGX_ARM_WS", str(Path(__file__).resolve().parents[2] / "agx_arm_ws"))
