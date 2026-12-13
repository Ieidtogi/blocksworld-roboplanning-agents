"""Simulated arm (the configured arm.model, see kinematics.py) with RosArm's interface; arm_status is always 0.

The pose comes from the URDF forward kinematics, and move_pose solves IK from the current joints,
so joints and pose always agree. A pose outside the joint limits is refused, as the real arm would
refuse it with arm_status 2 or 4.

Moves complete instantly unless sim.realtime is true. In realtime mode they take time at
sim.speed_mm_s / sim.speed_deg_s (the gripper at sim.gripper_speed_mm_s), and the state steps along
the path (joint interpolation for move_joints / move_p, a straight line for move_l), so a
visualizer shows the motion. estop() interrupts a realtime move.
"""
import math
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from . import kinematics
from .arm import ArmBase, ArmState, fmt_joints, fmt_pose

STEP_S = 0.02  # realtime state update period


class SimArm(ArmBase):
    def __init__(self, config, read_only=False):
        super().__init__(config, read_only)
        sim = config.get("sim") or {}
        self.realtime = bool(sim.get("realtime", False))
        self.speed_mm_s = float(sim.get("speed_mm_s", 50.0))
        self.speed_deg_s = float(sim.get("speed_deg_s", 30.0))
        self.gripper_speed_mm_s = float(sim.get("gripper_speed_mm_s", 40.0))
        self.speed_percent = self.speed_default
        self._stop = threading.Event()
        self._moving = False
        self._q = [0.0] * 6
        self._gripper_width = 0.0
        self._gripper_force = 0.0
        self._note = "sim"
        self.played = 0  # samples of the last planned path played (realtime)
        # Realtime pacing: called after each sample instead of sleeping STEP_S. Tests set it to step the sim
        # deterministically (record each sample, or hold the move at a chosen one) rather than depend on wall-clock speed.
        self.pace = None
        scan = config.get("scan_pose")
        if scan:
            # Home is outside the sim flange box, so start where the camera scan would.
            q = kinematics.ik([v / 1000.0 for v in scan["xyz_mm"]], [math.radians(v) for v in scan["rpy_deg"]])
            if q is None:
                self._note = "sim; scan_pose is unreachable, started at home"
            else:
                self._q = q
                self._note = "sim; started at scan_pose"

    def state(self):
        q = self._q  # replaced as a whole, never mutated, so this is a consistent snapshot
        xyz, rpy = kinematics.fk(q)
        return ArmState(
            joints_rad=list(q), xyz_m=[float(v) for v in xyz], rpy_rad=[float(v) for v in rpy],
            gripper_width_m=self._gripper_width, gripper_force_n=self._gripper_force,
            arm_status=0, motion_status=1 if self._moving else 0, err_status=0, enabled=True, note=self._note,
        )

    # Realtime playback.

    def _play(self, path):
        """Step the joints along path at STEP_S; False if estop interrupted it."""
        self._stop.clear()
        self._moving = True
        try:
            for q in path:
                if self._stop.is_set():
                    return False
                self._q = [float(v) for v in q]
                self._wait_step()
            return True
        finally:
            self._moving = False

    def _wait_step(self):
        if self.pace is not None:
            self.pace()
        else:
            time.sleep(STEP_S)

    def _speed_scale(self):
        """sim.speed_mm_s and sim.speed_deg_s are the speeds at arm.speed_percent_default."""
        return self.speed_percent / self.speed_default

    def _joint_path(self, q_to):
        start, end = np.asarray(self._q), np.asarray(q_to, dtype=float)
        span_deg = float(np.degrees(np.abs(end - start)).max())
        n = max(1, math.ceil(span_deg / (self.speed_deg_s * self._speed_scale()) / STEP_S))
        return [start + (k / n) * (end - start) for k in range(1, n + 1)]

    def _line_path(self, xyz_m, rpy_rad, q_end):
        """Joint waypoints along a straight flange line, or None if a waypoint has no IK."""
        xyz0, rpy0 = kinematics.fk(self._q)
        start, end = np.asarray(xyz0), np.asarray(xyz_m, dtype=float)
        rotations = R.from_euler("xyz", [rpy0, list(rpy_rad)])
        dist_mm = float(np.linalg.norm(end - start)) * 1000.0
        rot_deg = math.degrees((rotations[0].inv() * rotations[1]).magnitude())
        scale = self._speed_scale()
        n = max(1, math.ceil(max(dist_mm / (self.speed_mm_s * scale), rot_deg / (self.speed_deg_s * scale)) / STEP_S))
        slerp = Slerp([0.0, 1.0], rotations)
        path, seed = [], self._q
        for k in range(1, n):
            f = k / n
            q = kinematics.ik(start + f * (end - start), slerp([f])[0].as_euler("xyz"), seed)
            if q is None:
                return None
            path.append(q)
            seed = q
        path.append(q_end)
        return path

    def _stopped(self):
        return f"error: sim move stopped by estop at joints {fmt_joints(self._q)}"

    def _animate_width(self, width_m):
        """Move the fingers to width_m (over time in realtime mode); False if interrupted."""
        if not self.realtime:
            self._gripper_width = width_m
            return True
        start = self._gripper_width
        n = max(1, math.ceil(abs(width_m - start) * 1000.0 / self.gripper_speed_mm_s / STEP_S))
        self._stop.clear()
        self._moving = True
        try:
            for k in range(1, n + 1):
                if self._stop.is_set():
                    return False
                self._gripper_width = start + (k / n) * (width_m - start)
                self._wait_step()
            return True
        finally:
            self._moving = False

    # Backend hooks.

    def _set_speed(self, percent):
        self.speed_percent = percent
        return f"ok: sim speed {percent}%"

    def _move_joints(self, q_rad):
        if self.realtime and not self._play(self._joint_path(q_rad)):
            return self._stopped()
        self._q = list(q_rad)
        return f"ok: sim reached joints {fmt_joints(self._q)}"

    def _move_pose(self, xyz_m, rpy_rad, linear):
        q = kinematics.ik(xyz_m, rpy_rad, self._q)
        if q is None:
            return ("error: sim found no joint solution within the joint limits for "
                    f"{fmt_pose(xyz_m, rpy_rad)} (the real arm would report no IK solution or a joint limit)")
        kind = "move_l" if linear else "move_p"
        note = ""
        if self.realtime:
            path = self._line_path(xyz_m, rpy_rad, q) if linear else None
            if linear and path is None:
                note = " (no IK along the straight line, moved in joint space)"
            if not self._play(path or self._joint_path(q)):
                return self._stopped()
        self._q = q
        return f"ok: sim {kind} reached {fmt_pose(xyz_m, rpy_rad)}{note}"

    @property
    def stream_hz(self):
        return 1.0 / STEP_S

    def _follow_trajectory(self, times_s, points_rad):
        """Realtime: play the samples at their own times (STEP_S apart), stopping on estop or STOP's cancel flag.
        Otherwise jump to the end, as every sim move does."""
        if not self.realtime:
            self._q = [float(v) for v in points_rad[-1]]
            return f"ok: sim followed the planned path ({len(points_rad)} samples) to joints {fmt_joints(self._q)}"
        self._stop.clear()
        self._moving = True
        t0 = time.monotonic()
        try:
            for k, (t, q) in enumerate(zip(times_s, points_rad)):
                wait = t0 + t - time.monotonic()  # the trajectory's timing holds the speed
                if wait > 0:
                    time.sleep(wait)
                if self._stop.is_set() or self.cancel.is_set():
                    self.played = k
                    return (f"error: sim planned path stopped after {k} of {len(points_rad)} samples, "
                            f"holding joints {fmt_joints(self._q)}")
                self._q = [float(v) for v in q]
            self.played = len(points_rad)
            return f"ok: sim followed the planned path ({len(points_rad)} samples) to joints {fmt_joints(self._q)}"
        finally:
            self._moving = False

    def _set_gripper(self, width_m, force_n):
        self._gripper_force = force_n
        if not self._animate_width(width_m):
            return f"error: sim gripper stopped by estop at {self._gripper_width * 1000:.1f} mm"
        return f"ok: sim gripper at {width_m * 1000:.1f} mm, {force_n:g} N"

    def estop(self):
        if self._moving:
            self._stop.set()
            return "ok: sim estop: stopped the current move, holding position"
        return "ok: sim estop (nothing is moving)"
