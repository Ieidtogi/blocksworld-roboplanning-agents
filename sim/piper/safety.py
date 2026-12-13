"""Limit checks run on every arm command before it is sent.

Inputs are the values about to be commanded (m / rad); limits come from the config's `safety`
section (mm / degrees). Each check returns None if the move is allowed, else a sentence naming
the limit that refused it.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from . import kinematics

AXES = "xyz"
EPS = 1e-6  # mm / deg; keeps float noise from refusing a move that is exactly at a limit
# A joint step counts as over the cap only beyond this margin (the arm's arrival tolerance),
# so returning from an exact-cap move isn't refused because the arm settled a hair past it.
JOINT_STEP_MARGIN_DEG = 0.5


def _finite(values, n):
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.shape != (n,) or not np.all(np.isfinite(arr)):
        return None
    return arr


def _null_limits(cfg):
    """Names of null box limits, e.g. ['safety.flange_box_mm.x min']."""
    box = cfg["flange_box_mm"]
    return [f"safety.flange_box_mm.{axis} {side}"
            for axis in AXES for side, value in zip(("min", "max"), box[axis]) if value is None]


def box_is_set(cfg):
    return not _null_limits(cfg)


def _outside_box(xyz_m, cfg, what):
    box = cfg["flange_box_mm"]
    for axis, value_m in zip(AXES, xyz_m):
        lo, hi = box[axis]
        mm = value_m * 1000.0
        if mm < lo - EPS:
            return f"{what} {axis} {mm:.1f} mm is below the flange box min {lo:g} mm (safety.flange_box_mm.{axis})"
        if mm > hi + EPS:
            return f"{what} {axis} {mm:.1f} mm is above the flange box max {hi:g} mm (safety.flange_box_mm.{axis})"
    return None


def outside_box(xyz_m, cfg):
    """Why the flange at xyz_m is outside the box, or None. Only meaningful once box_is_set(cfg)."""
    return _outside_box(xyz_m, cfg, "flange")


def check_pose(target_xyz_m, target_rpy_rad, current_xyz_m, current_rpy_rad, cfg):
    """Check a flange pose target against the box, max_step_mm and max_rotation_deg."""
    target_xyz = _finite(target_xyz_m, 3)
    target_rpy = _finite(target_rpy_rad, 3)
    if target_xyz is None or target_rpy is None:
        return "target pose must be 3 finite xyz values and 3 finite rpy values"
    current_xyz = _finite(current_xyz_m, 3)
    current_rpy = _finite(current_rpy_rad, 3)
    if current_xyz is None or current_rpy is None:
        return "current pose is unknown, so the step size cannot be checked"

    nulls = _null_limits(cfg)
    for key in ("max_step_mm", "max_rotation_deg"):
        if cfg[key] is None:
            nulls.append(f"safety.{key}")
    if nulls:
        verb, obj = ("is", "it") if len(nulls) == 1 else ("are", "them")
        return f"{', '.join(nulls)} {verb} null in the config; set {obj} before Cartesian moves"

    reason = _outside_box(target_xyz, cfg, "target")
    if reason:
        return reason

    step_mm = float(np.linalg.norm(target_xyz - current_xyz)) * 1000.0
    if step_mm > cfg["max_step_mm"] + EPS:
        return f"step of {step_mm:.1f} mm exceeds safety.max_step_mm {cfg['max_step_mm']:g} mm"

    rotation = R.from_euler("xyz", current_rpy).inv() * R.from_euler("xyz", target_rpy)
    rotation_deg = math.degrees(rotation.magnitude())
    if rotation_deg > cfg["max_rotation_deg"] + EPS:
        return (f"rotation of {rotation_deg:.1f} deg exceeds "
                f"safety.max_rotation_deg {cfg['max_rotation_deg']:g} deg")
    return None


# Reach. The firmware solves its own IK for a Cartesian move. A target that needs a joint past its limit ends the
# move with arm_status 4, which then refuses every command until a recovery joint move. Pointing straight down, j5
# bends further the higher and farther out the flange is, so this happens easily there. So a Cartesian move is
# solved here first, along its whole line, and refused before it is sent.

JOINT_MARGIN_DEG = 0.5  # default for safety.joint_margin_deg; the lab arm stopped with j5 within 0.2 deg of its limit
REACH_SAMPLE_MM = 20.0  # a Cartesian line is checked every this far...
REACH_SAMPLE_DEG = 5.0  # ...and every this much rotation
REACH_JUMP_DEG = 30.0  # a solution this far from the previous sample's is a wrist flip, not the same move
ROOM_EPS_DEG = 0.05


def joint_margin(cfg):
    value = cfg.get("joint_margin_deg", JOINT_MARGIN_DEG)
    return JOINT_MARGIN_DEG if value is None else float(value)


def joint_room_deg(q_rad):
    """Per joint: degrees to its nearer limit (negative when outside)."""
    return [min(d - lo, hi - d) for d, (lo, hi) in zip(np.degrees(q_rad), kinematics.JOINT_LIMITS_DEG)]


def solve_with_room(xyz_m, rpy_rad, seed_q_rad, room_deg, near=False):
    """Joints (rad) that put the flange at this pose, with every joint at least room_deg inside its limits; else None.
    IK starts from seed_q_rad; near=True also requires the solution within REACH_JUMP_DEG of it (a short move)."""
    q = kinematics.ik(xyz_m, rpy_rad, seed_q_rad)
    if q is None:
        return None
    if near and max(abs(math.degrees(a - b)) for a, b in zip(q, seed_q_rad)) > REACH_JUMP_DEG:
        return None
    return q if min(joint_room_deg(q)) >= room_deg else None


def _tight_joint(q_rad, room_now, margin):
    """(joint index, room) of a joint closer than margin to its limit and closer than it is now, else None."""
    for i, room in enumerate(joint_room_deg(q_rad)):
        if room < margin and room < room_now[i] - ROOM_EPS_DEG:
            return i, room
    return None


def check_reach(target_xyz_m, target_rpy_rad, current_xyz_m, current_rpy_rad, current_q_rad, cfg):
    """Check a straight-line Cartesian move can be made within the joint limits. Along the line, every sample must have
    a joint solution close to the previous one, and no joint may come closer than safety.joint_margin_deg to its limit,
    unless it is already that close and the move takes it no closer (so backing away is always allowed)."""
    if current_q_rad is None or current_xyz_m is None or current_rpy_rad is None:
        return None  # nothing to start from; check_pose has already said what it could
    margin = joint_margin(cfg)
    start, end = np.asarray(current_xyz_m, dtype=float), np.asarray(target_xyz_m, dtype=float)
    rotations = R.from_euler("xyz", [list(current_rpy_rad), list(target_rpy_rad)])
    dist_mm = float(np.linalg.norm(end - start)) * 1000.0
    rot_deg = math.degrees((rotations[0].inv() * rotations[1]).magnitude())
    samples = max(1, math.ceil(dist_mm / REACH_SAMPLE_MM), math.ceil(rot_deg / REACH_SAMPLE_DEG))
    slerp = Slerp([0.0, 1.0], rotations)
    room_now = joint_room_deg(current_q_rad)
    q = list(current_q_rad)
    for k in range(1, samples + 1):
        f = k / samples
        xyz = start + f * (end - start)
        where = "the target" if k == samples else f"{100 * k // samples}% of the way"
        q_next = kinematics.ik(list(xyz), list(slerp([f])[0].as_euler("xyz")), q)
        if q_next is None or max(abs(math.degrees(a - b)) for a, b in zip(q_next, q)) > REACH_JUMP_DEG:
            return (f"out of reach: at {where} (x {xyz[0] * 1000:.0f} y {xyz[1] * 1000:.0f} z {xyz[2] * 1000:.0f} mm) no "
                    "joint solution within the limits continues this move. Pointing straight down, the arm reaches less "
                    "far the higher it is: lower first, or come closer to the base")
        tight = _tight_joint(q_next, room_now, margin)
        if tight:
            i, room = tight
            lo, hi = kinematics.JOINT_LIMITS_DEG[i]
            angle = math.degrees(q_next[i])
            limit = lo if angle - lo < hi - angle else hi
            return (f"out of reach: at {where} joint{i + 1} would be {angle:.1f} deg, within {margin:g} deg of its limit "
                    f"{limit:g} deg (safety.joint_margin_deg). Pointing straight down, the arm reaches less far the "
                    "higher it is: lower first, or come closer to the base")
        q = q_next
    return None


def check_joints(target_q_rad, current_q_rad, cfg, max_step_deg=None):
    """Check a joint target: per-joint step cap, and the flange box (via FK) once it is fully set.

    max_step_deg overrides safety.max_joint_step_deg for callers that need a bigger explicit move.
    """
    target = _finite(target_q_rad, 6)
    if target is None:
        return "joint target must be 6 finite values"
    current = _finite(current_q_rad, 6)
    if current is None:
        return "current joints are unknown, so the step size cannot be checked"

    if max_step_deg is None:
        limit, source = cfg["max_joint_step_deg"], "safety.max_joint_step_deg"
        if limit is None:
            return "safety.max_joint_step_deg is null in the config; set it before joint moves"
    else:
        limit, source = max_step_deg, "the caller's max_step_deg"
    for i, (t, c) in enumerate(zip(target, current)):
        step_deg = math.degrees(abs(t - c))
        if step_deg > limit + JOINT_STEP_MARGIN_DEG:
            return f"joint{i + 1} would move {step_deg:.1f} deg, over {source} {limit:g} deg"

    if box_is_set(cfg):
        xyz, _ = kinematics.fk(target)
        reason = _outside_box(xyz, cfg, "joint target puts flange")
        if reason:
            return reason
    return None


# Recovery: the arm was moved by hand while off and now rests outside its joint limits or the box, where every ordinary
# move is refused (each target is still outside). One confirmed joint move brings it back, under rules of its own.

RECOVERY_SAMPLES = 60
RECOVERY_TOL_MM = 1.0  # FK noise along the path that doesn't count as going further out


def _box_excess_mm(xyz_m, cfg):
    """Per axis, how far (mm) the flange is outside the box: 0 inside."""
    box = cfg["flange_box_mm"]
    out = []
    for axis, value_m in zip(AXES, xyz_m):
        lo, hi = box[axis]
        mm = value_m * 1000.0
        out.append(max(lo - mm, mm - hi, 0.0))
    return out


def check_recovery(target_q_rad, current_q_rad, cfg, samples=RECOVERY_SAMPLES):
    """Check a recovery joint move. The target must be inside the joint limits. There is no step cap: it is one move,
    which the person confirms. Once the box is fully set, the path, taken as the straight line in joint space that move_j
    interpolates, is sampled, and no sample may put the flange further outside the box, on any axis, than it is now. So
    an arm below the floor may only rise, and one inside the box stays in it."""
    target = _finite(target_q_rad, 6)
    if target is None:
        return "joint target must be 6 finite values"
    current = _finite(current_q_rad, 6)
    if current is None:
        return "current joints are unknown, so the path cannot be checked"
    for i, (t, (lo, hi)) in enumerate(zip(np.degrees(target), kinematics.JOINT_LIMITS_DEG)):
        if not lo - EPS <= t <= hi + EPS:
            return f"joint{i + 1} target {t:.1f} deg is outside its limit [{lo:g}, {hi:g}] deg"
    if not box_is_set(cfg):
        return None
    start = _box_excess_mm(kinematics.fk(current)[0], cfg)
    for k in range(1, samples + 1):
        q = current + (target - current) * (k / samples)
        excess = _box_excess_mm(kinematics.fk(q)[0], cfg)
        for axis, now, then in zip(AXES, start, excess):
            if then > now + RECOVERY_TOL_MM:
                where = "the target" if k == samples else f"{100 * k // samples}% of the way"
                return (f"at {where} the flange would be {then:.0f} mm outside the box on {axis}, further out than the "
                        f"{now:.0f} mm it is now (safety.flange_box_mm.{axis}). Move the arm closer by hand first")
    return None


# Planned trajectories (motion.backend: moveit). Added rules only: every check above still applies to every command,
# because each streamed sample is a command.

START_TOL_DEG = 0.5  # the first sample must be the arm's current joints


def check_trajectory(times_s, points_rad, current_q_rad, cfg, mcfg, speed_percent, joint_limits_deg=None):
    """Check a trajectory exactly as it will be sent (the streamed samples), before anything moves.

    times_s, points_rad: sample times (s, from 0, increasing) and joints (rad). cfg: the safety section; mcfg: the
    motion.moveit settings (config.motion_cfg). Every sample: finite, inside the joint limits, its FK flange inside
    flange_box_mm (refused while the box has a null limit). Between consecutive samples: at most max_waypoint_step_deg
    per joint, and within the per-command limits max_joint_step_deg, max_step_mm and max_rotation_deg; joint speed at
    most speed_percent / 100 x max_joint_speed_deg_s. The whole path: flange length at most max_path_mm, summed joint
    travel at most max_path_joint_deg. The first sample is the current joints. Returns None or the reason.
    """
    limits = joint_limits_deg if joint_limits_deg is not None else kinematics.JOINT_LIMITS_DEG
    try:
        times = np.asarray(times_s, dtype=float)
        points = np.asarray(points_rad, dtype=float)
    except (TypeError, ValueError):
        return "trajectory must be numbers"
    if points.ndim != 2 or points.shape[1] != 6 or len(points) == 0 or times.shape != (len(points),):
        return "trajectory must be N samples of 6 joints with N times"
    if not (np.all(np.isfinite(points)) and np.all(np.isfinite(times))):
        return "trajectory has non-finite values"
    if len(times) > 1 and np.any(np.diff(times) <= 0):
        return "trajectory times must increase"
    current = _finite(current_q_rad, 6)
    if current is None:
        return "current joints are unknown, so the trajectory's start cannot be checked"
    start_err = float(np.degrees(np.abs(points[0] - current)).max())
    if start_err > START_TOL_DEG + EPS:
        return f"the trajectory starts {start_err:.2f} deg from the current joints (the arm moved since planning)"
    nulls = _null_limits(cfg)
    for key in ("max_step_mm", "max_rotation_deg", "max_joint_step_deg"):
        if cfg[key] is None:
            nulls.append(f"safety.{key}")
    if nulls:
        return f"{', '.join(nulls)} null in the config; set them before planned moves"

    lo = np.radians([a for a, _ in limits])
    hi = np.radians([b for _, b in limits])
    for k, q in enumerate(points):
        bad = np.where((q < lo - 1e-9) | (q > hi + 1e-9))[0]
        if len(bad):
            i = int(bad[0])
            return (f"sample {k}: joint{i + 1} {math.degrees(q[i]):.1f} deg is outside its limit "
                    f"[{limits[i][0]:g}, {limits[i][1]:g}] deg")

    frames = [kinematics.fk(q) for q in points]
    for k, (xyz, _) in enumerate(frames):
        reason = _outside_box(xyz, cfg, f"sample {k} puts flange")
        if reason:
            return reason

    step_cap = min(float(mcfg["max_waypoint_step_deg"]), float(cfg["max_joint_step_deg"]))
    speed_cap = float(speed_percent) / 100.0 * float(mcfg["max_joint_speed_deg_s"])
    path_mm = joint_deg = 0.0
    for k in range(1, len(points)):
        dq = np.degrees(np.abs(points[k] - points[k - 1]))
        if dq.max() > step_cap + EPS:
            i = int(dq.argmax())
            return f"samples {k - 1}->{k}: joint{i + 1} steps {dq[i]:.2f} deg, over {step_cap:g} deg"
        speed = dq.max() / (times[k] - times[k - 1])
        if speed > speed_cap * 1.02 + EPS:
            return (f"samples {k - 1}->{k}: joint speed {speed:.1f} deg/s is over {speed_cap:.1f} deg/s "
                    f"({speed_percent:g} % of {mcfg['max_joint_speed_deg_s']:g})")
        (a, ra), (b, rb) = frames[k - 1], frames[k]
        step_mm = float(np.linalg.norm(np.asarray(b) - np.asarray(a))) * 1000.0
        if step_mm > cfg["max_step_mm"] + EPS:
            return f"samples {k - 1}->{k}: flange step {step_mm:.1f} mm exceeds safety.max_step_mm"
        rot = math.degrees((R.from_euler("xyz", ra).inv() * R.from_euler("xyz", rb)).magnitude())
        if rot > cfg["max_rotation_deg"] + EPS:
            return f"samples {k - 1}->{k}: rotation {rot:.1f} deg exceeds safety.max_rotation_deg"
        path_mm += step_mm
        joint_deg += float(dq.sum())
    if path_mm > float(mcfg["max_path_mm"]) + EPS:
        return f"the flange path is {path_mm:.0f} mm, over {mcfg['max_path_mm']:g} mm (motion.moveit.max_path_mm)"
    if joint_deg > float(mcfg["max_path_joint_deg"]) + EPS:
        return (f"the joints travel {joint_deg:.0f} deg in all, over {mcfg['max_path_joint_deg']:g} deg "
                "(motion.moveit.max_path_joint_deg)")
    return None
