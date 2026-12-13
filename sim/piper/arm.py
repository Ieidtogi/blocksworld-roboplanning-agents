"""Arm interface shared by RosArm and SimArm, and make_arm().

Units at this interface are metres, radians and newtons. Base frame: +x forward (the gripper
points along +x at home), +y left, +z up. Poses are the flange (tcp_offset is zero) with the
driver's roll/pitch/yaw convention: scipy "xyz", R = Rz(yaw) Ry(pitch) Rx(roll).
Every command returns a result string starting with "ok:" or "error:".
"""
import math
import threading
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from . import hardware_lock, kinematics, safety
from .config import SPEED_PERCENT_DEFAULTS, motion_cfg

JOINT_NAMES = kinematics.JOINT_NAMES
CANCELLED = "error: stopped: a hold was requested, so the rest of this motion was not sent"
GRIPPER_WIDTH_M = (0.0, 0.1)  # driver limits, agx_arm_ctrl/effector/agx_gripper.py; the model's
                              # stroke (config models.<model>.gripper_max_mm) may be smaller
GRIPPER_FORCE_N = (0.5, 3.0)

# Arrival tolerances.
JOINT_TOL_DEG = 0.5
POS_TOL_MM = 2.0
ROT_TOL_DEG = 0.5
GRIPPER_TOL_MM = 2.0
GRIPPER_STALL_S = 0.5

# The folded arm resting on its mechanical stops can read a few degrees outside a joint limit
# (e.g. joint2 -2.8 deg). Such a joint is moved back inside when a joint move leaves it out of range.
JOINT_NUDGE_MAX_DEG = 5.0  # only joints at most this far outside, and targets at most this far out
JOINT_NUDGE_INSIDE_DEG = 0.5  # nudged target: this far inside the nearest limit

TEACH_MODE_HINT = "press the teach button on the arm to leave it"

ARM_STATUS_TEXT = {  # agx_arm_ros README_EN.md, "Arm Status (arm_status)"
    0: "normal",
    1: "emergency stop",
    2: "no IK solution for the target",
    3: "target is at a singularity",
    4: "target joint angle out of range (joint limit)",
    5: "joint communication error",
    6: "joint brake not released",
    7: "collision detected",
    8: "overspeed during teach drag",
    9: "joint status abnormal",
    10: "other error",
    11: "teach mode: recording",
    12: "teach mode: executing",
    13: "teach mode: paused",
    14: "main controller over temperature",
    15: "release resistor over temperature",
}


def rpy_to_quat(rpy_rad):
    """[x, y, z, w], as agx_arm_ctrl builds tcp_pose (R.from_euler("xyz", ...).as_quat())."""
    return R.from_euler("xyz", rpy_rad).as_quat()


def quat_to_rpy(quat_xyzw):
    """Inverse of rpy_to_quat, as agx_arm_ctrl reads move_p / move_l targets."""
    return R.from_quat(quat_xyzw).as_euler("xyz")


def is_ok(result):
    return result.startswith("ok")


def fmt_joints(q_rad):
    return "[" + " ".join(f"{math.degrees(v):7.2f}" for v in q_rad) + "] deg"


def fmt_pose(xyz_m, rpy_rad):
    x, y, z = (v * 1000.0 for v in xyz_m)
    r, p, w = (math.degrees(v) for v in rpy_rad)
    return f"x {x:7.1f} y {y:7.1f} z {z:7.1f} mm  rpy {r:7.2f} {p:7.2f} {w:7.2f} deg"


def joint_excess_deg(index, q_rad):
    """How far (deg) joint index (0-based) at q_rad is outside its limit; 0 if inside."""
    lo, hi = kinematics.JOINT_LIMITS_DEG[index]
    deg = math.degrees(q_rad)
    return max(lo - deg, deg - hi, 0.0)


def joints_out_of_range(q_rad):
    """[(index, deg)] of the joints outside their limits."""
    return [(i, math.degrees(q)) for i, q in enumerate(q_rad) if joint_excess_deg(i, q) > 0]


def keep_inside_deg(deg, lo, hi):
    """deg, or JOINT_NUDGE_INSIDE_DEG inside the limit it is closer to than that. The firmware stops a move that ends on
    a limit (arm_status 4, then every command refused), and the arm settles a little either side of its target."""
    if deg < lo + JOINT_NUDGE_INSIDE_DEG:
        return lo + JOINT_NUDGE_INSIDE_DEG
    if deg > hi - JOINT_NUDGE_INSIDE_DEG:
        return hi - JOINT_NUDGE_INSIDE_DEG
    return deg


def keep_inside(q_rad):
    """q_rad with every joint at least JOINT_NUDGE_INSIDE_DEG inside its limits (outside ones too), and notes."""
    out, notes = [], []
    for i, (q, (lo, hi)) in enumerate(zip(q_rad, kinematics.JOINT_LIMITS_DEG)):
        deg = math.degrees(q)
        new = keep_inside_deg(deg, lo, hi)
        out.append(math.radians(new) if new != deg else q)
        if new != deg:
            notes.append(f"joint{i + 1} kept {JOINT_NUDGE_INSIDE_DEG:g} deg inside its limit ({deg:.2f} -> {new:g} deg)")
    return out, notes


def fit_joint_limits(target_rad, current_rad):
    """(targets, notes, error) for a joint move.

    A target outside its limit is refused, except for a joint that already sits at most
    JOINT_NUDGE_MAX_DEG outside it with a target at most that far out: that target is set
    JOINT_NUDGE_INSIDE_DEG inside the nearest limit, and a note says so. A target inside its limit but closer to it
    than JOINT_NUDGE_INSIDE_DEG is moved that far inside, with a note. Every returned target is at least
    JOINT_NUDGE_INSIDE_DEG inside its limits.
    """
    targets, notes = list(target_rad), []
    for i, (t, (lo, hi)) in enumerate(zip(target_rad, kinematics.JOINT_LIMITS_DEG)):
        t_deg = math.degrees(t)
        target_out = joint_excess_deg(i, t)
        if target_out == 0:
            new = keep_inside_deg(t_deg, lo, hi)
            if new != t_deg:
                targets[i] = math.radians(new)
                notes.append(f"joint{i + 1} kept {JOINT_NUDGE_INSIDE_DEG:g} deg inside its limit ({t_deg:.2f} -> {new:g} deg)")
            continue
        now_out = joint_excess_deg(i, current_rad[i])
        if 0 < now_out <= JOINT_NUDGE_MAX_DEG and target_out <= JOINT_NUDGE_MAX_DEG:
            new = lo + JOINT_NUDGE_INSIDE_DEG if t_deg < lo else hi - JOINT_NUDGE_INSIDE_DEG
            targets[i] = math.radians(new)
            notes.append(f"joint{i + 1} nudged from {t_deg:.1f} to {new:g} deg to enter its limit")
        else:
            return None, [], f"error: joint{i + 1} target {t_deg:.1f} deg is outside its limit [{lo:g}, {hi:g}] deg"
    return targets, notes, None


def fk_line(st):
    """FK(joints) flange pose and its difference from tcp_pose: the model the safety check uses."""
    if st.joints_rad is None:
        return "FK      unknown (no joints)"
    xyz, rpy = kinematics.fk(st.joints_rad)
    line = "FK      " + fmt_pose(xyz, rpy)
    if st.xyz_m is not None:
        pos, rot = pose_error(st.xyz_m, st.rpy_rad, xyz, rpy)
        line += f"   tcp_pose - FK: {pos:.1f} mm, {rot:.2f} deg"
    return line


def pose_error(xyz_a, rpy_a, xyz_b, rpy_b):
    """(position error mm, rotation error deg) between two poses."""
    pos = float(np.linalg.norm(np.subtract(xyz_a, xyz_b))) * 1000.0
    rot = math.degrees((R.from_euler("xyz", rpy_a).inv() * R.from_euler("xyz", rpy_b)).magnitude())
    return pos, rot


@dataclass
class ArmState:
    joints_rad: list = None
    xyz_m: list = None
    rpy_rad: list = None
    gripper_width_m: float = None
    gripper_force_n: float = None
    arm_status: int = None
    motion_status: int = None
    err_status: int = None
    enabled: bool = None
    note: str = ""
    teach_mode: bool = None  # the firmware is in drag-teach mode, where it ignores motion commands

    def summary(self):
        lines = []
        lines.append("joints  " + (fmt_joints(self.joints_rad) if self.joints_rad is not None else "unknown"))
        lines.append("flange  " + (fmt_pose(self.xyz_m, self.rpy_rad) if self.xyz_m is not None else "unknown"))
        if self.gripper_width_m is None:
            gripper = "unknown"
        else:
            force = "" if self.gripper_force_n is None else f"  {self.gripper_force_n:.2f} N"
            gripper = f"{self.gripper_width_m * 1000.0:.1f} mm{force}"
        if self.arm_status is None:
            status = "arm_status unknown"
        else:
            status = (f"arm_status {self.arm_status} ({ARM_STATUS_TEXT.get(self.arm_status, 'unknown code')})"
                      f"  motion_status {self.motion_status}  err_status {self.err_status}")
        enabled = {True: "yes", False: "NO", None: "unknown"}[self.enabled]
        lines.append(f"gripper {gripper}   {status}   enabled {enabled}")
        if self.teach_mode:
            lines.append("mode    TEACH (drag) mode: motion commands are ignored; " + TEACH_MODE_HINT)
        if self.note:
            lines.append("note    " + self.note)
        return "\n".join(lines)


def _floats(values, n):
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError):
        return None
    if len(out) != n or not all(math.isfinite(v) for v in out):
        return None
    return out


class ArmBase:
    """Validates and safety-checks every command, then hands it to the backend's _hooks."""

    def __init__(self, config, read_only=False):
        self.config = config
        self.safety_cfg = config["safety"]
        self.read_only = read_only
        model = (config.get("models") or {}).get((config.get("arm") or {}).get("model"), {})
        self.gripper_max_m = min(GRIPPER_WIDTH_M[1], model.get("gripper_max_mm", 100.0) / 1000.0)
        arm = {**SPEED_PERCENT_DEFAULTS, **(config.get("arm") or {})}
        self.speed_range = (arm["speed_percent_min"], arm["speed_percent_max"])
        self.speed_default = arm["speed_percent_default"]
        self.speed_percent = None  # the backend's current speed, None if unknown
        # Set to refuse further commands. The driver's estop holds position, but the wait for the
        # current move can still end "ok", so a multi-step move would otherwise send its next step.
        self.cancel = threading.Event()

    # Backend hooks.
    def state(self):
        raise NotImplementedError

    def estop(self):
        raise NotImplementedError

    def _move_joints(self, q_rad):
        raise NotImplementedError

    def _move_pose(self, xyz_m, rpy_rad, linear):
        raise NotImplementedError

    def _recover_joints(self, q_rad):
        """The backend's recovery move. RosArm's also runs while the firmware reports a joint limit."""
        return self._move_joints(q_rad)

    def _set_gripper(self, width_m, force_n):
        raise NotImplementedError

    def _set_speed(self, percent):
        raise NotImplementedError

    def _follow_trajectory(self, times_s, points_rad):
        raise NotImplementedError

    stream_hz = 50.0  # the rate a planned trajectory is sampled and sent at; RosArm takes motion.moveit.stream_hz

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # Public commands.
    def move_joints(self, q_rad, max_step_deg=None):
        """Move to 6 joint angles (rad). max_step_deg overrides safety.max_joint_step_deg.

        A joint resting slightly outside its limit is nudged back in (see fit_joint_limits); the
        result then says so."""
        if self.read_only:
            return "error: this arm was opened read-only"
        if self.cancel.is_set():
            return CANCELLED
        q = _floats(q_rad, 6)
        if q is None:
            return "error: move_joints needs 6 finite joint angles in radians"
        st = self.state()
        if st.joints_rad is None:
            return f"error: current joints unknown ({st.note or 'no feedback'})"
        q, nudges, error = fit_joint_limits(q, st.joints_rad)
        if error:
            return error
        reason = safety.check_joints(q, st.joints_rad, self.safety_cfg, max_step_deg)
        if reason:
            return f"error: safety refused the move: {reason}" + "".join(f"; {n}" for n in nudges)
        return self._move_joints(q) + "".join(f"; {n}" for n in nudges)

    def recover_joints(self, q_rad):
        """One joint move back from where ordinary moves are refused: joints outside their limits, or the flange outside
        the box. safety.check_recovery replaces the usual checks: the target inside the limits, and a path that never
        goes further outside the box. Only for a move the person has confirmed, such as the setup wizard's Go to zero."""
        if self.read_only:
            return "error: this arm was opened read-only"
        if self.cancel.is_set():
            return CANCELLED
        q = _floats(q_rad, 6)
        if q is None:
            return "error: recover_joints needs 6 finite joint angles in radians"
        st = self.state()
        if st.joints_rad is None:
            return f"error: current joints unknown ({st.note or 'no feedback'})"
        reason = safety.check_recovery(q, st.joints_rad, self.safety_cfg)
        if reason:
            return f"error: safety refused the recovery move: {reason}"
        q, notes = keep_inside(q)  # inside, as checked; now also not on a limit
        return self._recover_joints(q) + "".join(f"; {n}" for n in notes)

    def _settle(self, xyz_m, rpy_rad, result):
        """After a move that counts as reached (within POS_TOL_MM), wait for the arm to finish converging. The backend
        that keeps moving after "reached" (RosArm) overrides this; elsewhere the result stands."""
        return result

    def move_pose(self, xyz_m, rpy_rad, linear=False, settle=False):
        """Move the flange to xyz (m) / rpy (rad). linear=True uses move_l, else move_p. settle: once reached, wait
        until it has converged (the last step of a move, where the fingertip ends up: a grasp height)."""
        if self.read_only:
            return "error: this arm was opened read-only"
        if self.cancel.is_set():
            return CANCELLED
        xyz = _floats(xyz_m, 3)
        rpy = _floats(rpy_rad, 3)
        if xyz is None or rpy is None:
            return "error: move_pose needs 3 finite xyz values (m) and 3 finite rpy values (rad)"
        st = self.state()
        if st.xyz_m is None:
            return f"error: current pose unknown ({st.note or 'no feedback'})"
        reason = (safety.check_pose(xyz, rpy, st.xyz_m, st.rpy_rad, self.safety_cfg)
                  or safety.check_reach(xyz, rpy, st.xyz_m, st.rpy_rad, st.joints_rad, self.safety_cfg))
        if reason:
            return f"error: safety refused the move: {reason}"
        result = self._move_pose(xyz, rpy, bool(linear))
        return self._settle(xyz, rpy, result) if settle and is_ok(result) else result

    def follow_trajectory(self, trajectory, extra_check=None):
        """Run a planned trajectory (motion_plan.Trajectory) exactly as validated: it is sampled at stream_hz, every
        sample goes through safety.check_trajectory (and extra_check(times, points), the tool layer's fingertip floor),
        and only then is anything sent. STOP (the cancel flag) ends it between samples."""
        if self.read_only:
            return "error: this arm was opened read-only"
        if self.cancel.is_set():
            return CANCELLED
        st = self.state()
        if st.joints_rad is None:
            return f"error: current joints unknown ({st.note or 'no feedback'})"
        times, points = trajectory.sample(self.stream_hz)
        _, mcfg = motion_cfg(self.config)
        speed = self.speed_percent if self.speed_percent is not None else self.speed_default
        reason = safety.check_trajectory(times, points, st.joints_rad, self.safety_cfg, mcfg, speed)
        if reason is None and extra_check is not None:
            reason = extra_check(times, points)
        if reason:
            return f"error: safety refused the planned path: {reason}"
        if len(points) == 1:
            return "ok: already there"
        return self._follow_trajectory(times, points)

    def set_speed_percent(self, percent):
        """Set the speed of arm moves, as a whole percent of full speed inside speed_range. The gripper
        is not affected. The new speed lasts until changed, also after this process exits."""
        if self.read_only:
            return "error: this arm was opened read-only"
        value = _floats([percent], 1)
        if value is None or value[0] != int(value[0]):
            return f"error: speed must be a whole percent, got {percent!r}"
        low, high = self.speed_range
        if not low <= value[0] <= high:
            return f"error: speed {value[0]:g}% is outside {low} to {high}% (arm.speed_percent_min / _max)"
        return self._set_speed(int(value[0]))

    def set_gripper(self, width_m, force_n=1.0):
        """Open/close the gripper to width_m (0 to the model's max) with force_n (0.5 to 3.0 N)."""
        if self.read_only:
            return "error: this arm was opened read-only"
        if self.cancel.is_set():
            return CANCELLED
        vals = _floats([width_m, force_n], 2)
        if vals is None:
            return "error: set_gripper needs a finite width (m) and force (N)"
        width, force = vals
        if not GRIPPER_WIDTH_M[0] <= width <= self.gripper_max_m:
            return f"error: gripper width {width * 1000:.1f} mm is outside 0 to {self.gripper_max_m * 1000:g} mm"
        if not GRIPPER_FORCE_N[0] <= force <= GRIPPER_FORCE_N[1]:
            return f"error: gripper force {force:g} N is outside {GRIPPER_FORCE_N[0]:g} to {GRIPPER_FORCE_N[1]:g} N"
        return self._set_gripper(width, force)


# Multi-step moves. Each step is an ordinary move_pose / move_joints, so every safety check applies.

def move_pose_in_steps(arm, xyz_m, rpy_rad, linear=True, fraction=0.9):
    """Straight-line move split into steps of at most fraction x max_step_mm and max_rotation_deg.

    Returns the first failing result unchanged (e.g. a safety refusal), else the last result.
    """
    st = arm.state()
    if st.xyz_m is None:
        return f"error: current pose unknown ({st.note or 'no feedback'})"
    start, end = np.asarray(st.xyz_m), np.asarray(xyz_m, dtype=float)
    rotations = R.from_euler("xyz", [st.rpy_rad, list(rpy_rad)])
    dist_mm = float(np.linalg.norm(end - start)) * 1000.0
    rot_deg = math.degrees((rotations[0].inv() * rotations[1]).magnitude())
    steps = 1
    for amount, limit in ((dist_mm, arm.safety_cfg["max_step_mm"]), (rot_deg, arm.safety_cfg["max_rotation_deg"])):
        if limit:
            steps = max(steps, math.ceil(amount / (fraction * limit)))
    slerp = Slerp([0.0, 1.0], rotations)
    result = "ok: already there"
    for k in range(1, steps + 1):
        f = k / steps
        result = arm.move_pose(list(start + f * (end - start)), list(slerp([f])[0].as_euler("xyz")), linear=linear,
                               settle=k == steps)
        if not is_ok(result):
            return result
    return result


# Heights within reach. Pointing straight down, the arm reaches less far the higher it is, so a lift or a crossing far
# out goes only as high as the joints allow, with this much more room than safety.joint_margin_deg.
PLAN_EXTRA_ROOM_DEG = 0.5
REACH_SEARCH_STEP_M = 0.005
TRAVEL_MIN_CLEAR_M = 0.010  # a crossing is at least this far above the target, or it is refused
BACK_OFF_ROOM_DEG = 2.0  # back_off_plan: every joint at least this much more than the margin inside its limits
BACK_OFF_INWARD_MM = (10.0, 20.0, 30.0, 40.0)
BACK_OFF_UP_MM = 2.0


def _plan_room(arm):
    return safety.joint_margin(arm.safety_cfg) + PLAN_EXTRA_ROOM_DEG


def reachable_z(arm, xy_m, rpy_rad, z_low_m, z_high_m, seed_q_rad):
    """The highest z from z_high_m down to z_low_m (in 5 mm steps) where the flange can be at xy_m, pointing rpy_rad,
    with room to spare at every joint; None if nowhere."""
    z = z_high_m
    while True:
        if safety.solve_with_room([xy_m[0], xy_m[1], z], rpy_rad, seed_q_rad, _plan_room(arm)) is not None:
            return z
        if z <= z_low_m + 1e-9:
            return None
        z = max(z_low_m, z - REACH_SEARCH_STEP_M)


def lift_within_reach(arm, lift_m):
    """Straight up by lift_m, or as far as the joints allow. Returns the move result."""
    st = arm.state()
    if st.xyz_m is None:
        return f"error: current pose unknown ({st.note or 'no feedback'})"
    z = reachable_z(arm, st.xyz_m, st.rpy_rad, st.xyz_m[2], st.xyz_m[2] + lift_m, st.joints_rad)
    if z is None or z - st.xyz_m[2] < 0.0005:
        return "ok: no room to lift here (a joint is at its limit); move closer to the base first"
    result = move_pose_in_steps(arm, [st.xyz_m[0], st.xyz_m[1], z], st.rpy_rad)
    short = lift_m - (z - st.xyz_m[2])
    return result if short < 0.0005 or not is_ok(result) else f"{result} (lifted {(z - st.xyz_m[2]) * 1000:.0f} mm: higher is out of reach here)"


def travel_to(arm, xyz_m, rpy_rad, lift_m):
    """Move across at lift_m above the target, then descend. Starting lower, it first lifts straight
    up to that height; starting higher, the crossing descends (high straight-down poses far out are
    out of reach). The crossing is lower where lift_m above the target, or above the start, is out of reach,
    but at least TRAVEL_MIN_CLEAR_M above the target."""
    st = arm.state()
    if st.xyz_m is None:
        return f"error: current pose unknown ({st.note or 'no feedback'})"
    want = xyz_m[2] + lift_m
    travel_z = reachable_z(arm, xyz_m, rpy_rad, min(want, xyz_m[2] + TRAVEL_MIN_CLEAR_M), want, st.joints_rad)
    if travel_z is None:
        return (f"error: out of reach: no room to travel above x {xyz_m[0] * 1000:.0f} y {xyz_m[1] * 1000:.0f} mm "
                f"(a joint would be near its limit even {TRAVEL_MIN_CLEAR_M * 1000:g} mm above the target); bring it closer "
                "to the base")
    if st.xyz_m[2] < travel_z:
        start_z = reachable_z(arm, st.xyz_m, st.rpy_rad, st.xyz_m[2], travel_z, st.joints_rad)
        travel_z = st.xyz_m[2] if start_z is None else start_z
    legs = [([st.xyz_m[0], st.xyz_m[1], max(st.xyz_m[2], travel_z)], st.rpy_rad),
            ([xyz_m[0], xyz_m[1], travel_z], rpy_rad),
            (list(xyz_m), rpy_rad)]
    result = "ok: already there"
    for leg_xyz, leg_rpy in legs:
        now = arm.state()
        pos, rot = pose_error(now.xyz_m, now.rpy_rad, leg_xyz, leg_rpy)
        if pos < 0.1 and rot < 0.05:
            continue
        result = move_pose_in_steps(arm, leg_xyz, leg_rpy)
        if not is_ok(result):
            return result
    return result


def go_to_scan_pose(arm, scan, max_step_deg):
    """Lift straight up to the scan height if below it, then move_joints to the saved scan joints.

    Where straight up to the scan height is out of reach (far out, pointing down), it lifts as far as it can, crosses
    over the scan point at that height, and lifts the rest of the way there.
    scan: the dict saved in scan_pose.yaml. max_step_deg is the explicit joint step limit.
    """
    st = arm.state()
    if st.xyz_m is None:
        return f"error: current pose unknown ({st.note or 'no feedback'})"
    scan_z = scan["xyz_mm"][2] / 1000.0
    if st.xyz_m[2] < scan_z - 0.001:
        z = reachable_z(arm, st.xyz_m, st.rpy_rad, st.xyz_m[2], scan_z, st.joints_rad)
        z = st.xyz_m[2] if z is None else z
        scan_xy = [v / 1000.0 for v in scan["xyz_mm"][:2]]
        legs = [[st.xyz_m[0], st.xyz_m[1], z]]
        if z < scan_z - 0.001:
            legs += [[scan_xy[0], scan_xy[1], z], [scan_xy[0], scan_xy[1], scan_z]]
        for leg in legs:
            now = arm.state()
            if float(np.linalg.norm(np.subtract(now.xyz_m, leg))) < 0.0001:
                continue
            result = move_pose_in_steps(arm, leg, st.rpy_rad)
            if not is_ok(result):
                return result
    return move_joints_in_steps(arm, [math.radians(v) for v in scan["joints_deg"]], max_step_deg)


def move_joints_in_steps(arm, q_rad, max_step_deg):
    """move_joints to q_rad, split into equal joint-space steps of at most max_step_deg each, so that a big turn of one
    joint (joint6 back from a rotated grasp: 90 deg) is allowed instead of refused. Each step is an ordinary move_joints
    with its own safety checks. Returns the first failing result, else the last."""
    st = arm.state()
    if st.joints_rad is None or not max_step_deg:
        return arm.move_joints(q_rad, max_step_deg=max_step_deg)
    start, end = np.asarray(st.joints_rad, dtype=float), np.asarray(q_rad, dtype=float)
    largest = max(abs(math.degrees(v)) for v in end - start)
    steps = max(1, math.ceil(largest / (0.95 * max_step_deg)))
    result = "ok: already there"
    for k in range(1, steps + 1):
        result = arm.move_joints(list(start + k / steps * (end - start)), max_step_deg=max_step_deg)
        if not is_ok(result):
            return result
    return result


def back_off_plan(arm):
    """A joint target back from a joint limit, for recover_joints after the firmware stopped a move there (arm_status 4).
    It keeps the orientation and moves 10 to 40 mm closer to the base and 2 mm up, the nearest that leaves every joint
    BACK_OFF_ROOM_DEG more than the margin inside its limits; else it moves only the joints that need it, that far
    inside. Returns (q_rad, what it does) or (None, why not)."""
    st = arm.state()
    if st.joints_rad is None:
        return None, f"current joints unknown ({st.note or 'no feedback'})"
    room = safety.joint_margin(arm.safety_cfg) + BACK_OFF_ROOM_DEG
    if st.xyz_m is not None and st.rpy_rad is not None:
        x, y, z = st.xyz_m
        r = math.hypot(x, y)
        for mm in BACK_OFF_INWARD_MM:
            if r <= mm / 1000.0:
                break
            f = (r - mm / 1000.0) / r
            q = safety.solve_with_room([x * f, y * f, z + BACK_OFF_UP_MM / 1000.0], st.rpy_rad, st.joints_rad, room, near=True)
            if q is not None:
                return q, f"{mm:g} mm closer to the base, same orientation"
    q = [math.radians(min(max(math.degrees(v), lo + room), hi - room))
         for v, (lo, hi) in zip(st.joints_rad, kinematics.JOINT_LIMITS_DEG)]
    moved = [f"joint{i + 1}" for i, (a, b) in enumerate(zip(q, st.joints_rad)) if abs(a - b) > 1e-9]
    if not moved:
        return list(st.joints_rad), "no joint is near its limit; the same joints are sent again"
    return q, f"{', '.join(moved)} moved {room:g} deg inside the limit (the orientation changes a little: re-straighten)"


def make_arm(config, backend=None, read_only=False):
    """RosArm or SimArm. backend overrides config["backend"].

    A commanding ros arm takes the hardware lock first and raises hardware_lock.Busy if someone else
    holds it; close() releases it. Read-only arms and the sim take no lock."""
    backend = backend or config["backend"]
    if backend == "sim":
        from .sim_arm import SimArm
        return SimArm(config, read_only=read_only)
    if backend == "ros":
        if read_only:
            from .ros_arm import RosArm
            return RosArm(config, read_only=True)
        lock = hardware_lock.hardware_lock().acquire()
        try:
            from .ros_arm import RosArm
            arm = RosArm(config)
        except BaseException:
            lock.release()
            raise
        close = arm.close

        def close_and_release():
            try:
                close()
            finally:
                lock.release()

        arm.close = close_and_release
        return arm
    raise ValueError(f"unknown backend {backend!r}, expected 'ros' or 'sim'")
