"""Flange kinematics of the configured AgileX arm model. Units: metres and radians.

The model (config arm.model: piper | piper_h | piper_l | piper_x) is read from agx_arm_description's
URDF: <urdf_dir>/<model>/urdf/<model>_description.urdf, joint1..joint6 (flange = link6). Joint limits
are the URDF <limit> tags, checked against pyAgxArm's ROBOT_JOINT_LIMIT_PRESET_DEG; any
disagreement is reported on stderr and the stricter limit is used. An optional fixed tool transform
(arm.firmware_tool_transform: model flange -> the firmware's tcp_pose frame, fitted with
scripts/fit_models.py) makes fk() match /feedback/tcp_pose. Orientations use the driver's
roll/pitch/yaw convention: scipy "xyz", R = Rz(yaw) Ry(pitch) Rx(roll).

load_config() calls set_model(); until then the model is the standard piper.
"""
import ast
import math
import os
import site
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

MODELS = ("piper", "piper_h", "piper_l", "piper_x")
DEFAULT_MODEL = "piper"
# AGX_ARM_WS is exported by scripts/ros_env.sh; without it, the workspace next to this repo.
DEFAULT_URDF_DIR = (Path(os.environ.get("AGX_ARM_WS") or Path(__file__).resolve().parents[2] / "agx_arm_ws").expanduser()
                    / "src" / "agx_arm_ros" / "src" / "agx_arm_description" / "agx_arm_urdf")
JOINT_NAMES = [f"joint{i}" for i in range(1, 7)]

IK_POS_TOL_M = 0.0005
IK_ROT_TOL_RAD = math.radians(0.1)
# IK starting points (deg), tried after the caller's seed. The PiPER (j4 = forearm roll) bends the
# wrist on j5; the PiPER-X pitches on j4.
_IK_SEEDS_DEG = {
    "piper_x": ((0, 45, -45, 0, 0, 0), (0, 85, -80, 80, 0, 0), (0, 120, -120, 40, 0, 0)),
    "piper": ((0, 90, -90, 0, 60, 0), (0, 60, -60, 0, 60, 0), (0, 100, -120, 0, 50, 0),
              (0, 45, -100, 0, 60, 0), (0, 130, -150, 0, 30, 0), (0, 45, -45, 0, 0, 0)),
}


def _transform(xyz, rotation):
    T = np.eye(4)
    T[:3, :3] = rotation.as_matrix()
    T[:3, 3] = xyz
    return T


def _rz(q):
    c, s = math.cos(q), math.sin(q)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def tool_matrix(tool):
    """4x4 (m) from {xyz_mm, rpy_deg}, or identity for None."""
    if not tool:
        return np.eye(4)
    return _transform(np.asarray(tool["xyz_mm"], dtype=float) / 1000.0,
                      R.from_euler("xyz", tool["rpy_deg"], degrees=True))


# pyAgxArm presets, read from its source without importing the SDK (it lives in ~/.local).

def _sdk_constants_path():
    roots = [site.getusersitepackages(), *sys.path]
    for root in roots:
        path = Path(root) / "pyAgxArm" / "api" / "constants.py"
        if path.is_file():
            return path
    return None


def sdk_presets():
    """{"limits_deg": {...}, "mdh": {...}} from pyAgxArm/api/constants.py, or {} if not installed."""
    path = _sdk_constants_path()
    if path is None:
        return {}
    wanted = {"ROBOT_JOINT_LIMIT_PRESET_DEG": "limits_deg", "ROBOT_MDH_PRESET": "mdh"}
    out = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in wanted:
            out[wanted[node.targets[0].id]] = ast.literal_eval(node.value)
    return out


def mdh_fk_matrix(mdh, q_rad):
    """Flange transform from modified DH rows (d, a, alpha, theta_offset): Rx(alpha) Tx(a) Rz(theta) Tz(d)."""
    T = np.eye(4)
    for (d, a, alpha, offset), q in zip(mdh, q_rad):
        ca, sa = math.cos(alpha), math.sin(alpha)
        ct, st = math.cos(q + offset), math.sin(q + offset)
        T = T @ np.array([[ct, -st, 0, a], [ca * st, ca * ct, -sa, -sa * d], [sa * st, sa * ct, ca, ca * d],
                          [0, 0, 0, 1]])
    return T


class ArmModel:
    """FK / IK of one arm model, with an optional tool transform to the firmware frame."""

    def __init__(self, name=DEFAULT_MODEL, urdf_dir=None, tool_transform=None):
        if name not in MODELS:
            raise ValueError(f"unknown arm model {name!r}, expected one of {MODELS}")
        self.name = name
        self.urdf_path = Path(urdf_dir or DEFAULT_URDF_DIR).expanduser() / name / "urdf" / f"{name}_description.urdf"
        if not self.urdf_path.is_file():
            raise FileNotFoundError(f"URDF for {name} not found: {self.urdf_path} (set arm.urdf_dir)")
        joints = {j.get("name"): j for j in ET.parse(self.urdf_path).getroot().findall("joint")}
        self._origins, urdf_limits = [], []
        for jn in JOINT_NAMES:
            o, lim = joints[jn].find("origin"), joints[jn].find("limit")
            xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
            rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
            self._origins.append(_transform(xyz, R.from_euler("xyz", rpy)))
            urdf_limits.append((math.degrees(float(lim.get("lower"))), math.degrees(float(lim.get("upper")))))
        self.urdf_limits_deg = tuple(urdf_limits)
        sdk = sdk_presets().get("limits_deg", {}).get(name)
        self.sdk_limits_deg = None if sdk is None else tuple(tuple(sdk[jn]) for jn in JOINT_NAMES)
        self.limit_disagreements = []
        limits = list(self.urdf_limits_deg)
        if self.sdk_limits_deg:
            for i, (u, s) in enumerate(zip(self.urdf_limits_deg, self.sdk_limits_deg)):
                if abs(u[0] - s[0]) > 0.01 or abs(u[1] - s[1]) > 0.01:
                    self.limit_disagreements.append(
                        f"{name} joint{i + 1}: URDF [{u[0]:.2f}, {u[1]:.2f}] vs SDK [{s[0]:g}, {s[1]:g}] deg")
                    limits[i] = (max(u[0], s[0]), min(u[1], s[1]))
        self.joint_limits_deg = tuple((round(lo, 4) + 0.0, round(hi, 4) + 0.0) for lo, hi in limits)
        self.tool = tool_matrix(tool_transform)
        self._tool_inv = np.linalg.inv(self.tool)
        self._lo = np.radians([lo for lo, _ in self.joint_limits_deg])
        self._hi = np.radians([hi for _, hi in self.joint_limits_deg])
        self._seeds = [np.radians(s) for s in _IK_SEEDS_DEG.get(name, _IK_SEEDS_DEG["piper"])]

    def urdf_flange_matrix(self, q_rad):
        """The URDF's link6 pose (no tool transform)."""
        T = np.eye(4)
        for A, q in zip(self._origins, q_rad):
            T = T @ A @ _rz(q)
        return T

    def link_frames(self, q_rad):
        """4x4 base -> each joint's frame (joint1..joint6, the last is the flange), from the URDF: for drawing the arm,
        not for commanding it."""
        T, frames = np.eye(4), []
        for A, q in zip(self._origins, q_rad):
            T = T @ A @ _rz(q)
            frames.append(T.copy())
        return frames

    def fk_matrix(self, q_rad):
        """4x4 base -> flange (firmware tcp_pose frame) for joint angles q_rad."""
        return self.urdf_flange_matrix(q_rad) @ self.tool

    def fk(self, q_rad):
        T = self.fk_matrix(q_rad)
        return T[:3, 3].copy(), R.from_matrix(T[:3, :3]).as_euler("xyz")

    def ik(self, xyz_m, rpy_rad, q_seed=None):
        """Joints (list, rad) putting the flange at (xyz_m, rpy_rad) within the limits, or None."""
        target = _transform(np.asarray(xyz_m, dtype=float), R.from_euler("xyz", rpy_rad)) @ self._tool_inv
        target_p, target_r = target[:3, 3], R.from_matrix(target[:3, :3])

        def residual(q):
            T = self.urdf_flange_matrix(q)
            dp = (T[:3, 3] - target_p) * 1000.0  # mm
            dr = (R.from_matrix(T[:3, :3]).inv() * target_r).as_rotvec() * 100.0  # ~1.7 per degree
            return np.concatenate([dp, dr])

        seeds = list(self._seeds)
        if q_seed is not None:
            seeds.insert(0, np.asarray(q_seed, dtype=float))
        for seed in seeds:
            x0 = np.clip(seed, self._lo + 1e-6, self._hi - 1e-6)
            q = least_squares(residual, x0, bounds=(self._lo, self._hi), xtol=1e-12, ftol=1e-12).x
            T = self.urdf_flange_matrix(q)
            if (np.linalg.norm(T[:3, 3] - target_p) <= IK_POS_TOL_M
                    and (R.from_matrix(T[:3, :3]).inv() * target_r).magnitude() <= IK_ROT_TOL_RAD):
                return [float(v) for v in q]
        return None


# The active model, used by the module-level functions below.

_model = None
JOINT_LIMITS_DEG = None


def set_model(name=DEFAULT_MODEL, urdf_dir=None, tool_transform=None):
    """Make `name` the active model (load_config() calls this from the config's arm section)."""
    global _model, JOINT_LIMITS_DEG
    _model = ArmModel(name, urdf_dir, tool_transform)
    JOINT_LIMITS_DEG = _model.joint_limits_deg
    for message in _model.limit_disagreements:
        print(f"warning: joint limit disagreement, using the stricter: {message}", file=sys.stderr)
    return _model


def model():
    return _model


def fk_matrix(q_rad):
    return _model.fk_matrix(q_rad)


def link_frames(q_rad):
    return _model.link_frames(q_rad)


def fk(q_rad):
    """Flange pose (xyz_m, rpy_rad) of the active model for joint angles q_rad."""
    return _model.fk(q_rad)


def ik(xyz_m, rpy_rad, q_seed=None):
    return _model.ik(xyz_m, rpy_rad, q_seed)


set_model(DEFAULT_MODEL)
