"""YAML config loading. Config values are in mm and degrees; the arm classes convert to m / rad.

A file containing `base: <other.yaml>` is merged on top of that file (path relative to the
including file): nested dicts merge key by key, anything else (lists, scalars) replaces.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "config.yaml"
BACKENDS = ("ros", "sim")
MODELS = ("piper", "piper_h", "piper_l", "piper_x")  # kinematics.MODELS
DETECT_MODES = ("color", "dark", "table")
SPEED_PERCENT_DEFAULTS = {"speed_percent_min": 5, "speed_percent_default": 10, "speed_percent_max": 30}
# The optional fixed side camera (cameras.side). A bare file name for intrinsics / extrinsics means one in calib_dir.
SIDE_DEFAULTS = {"enabled": False, "device": None, "width": 1280, "height": 720, "controls": {},
                 "intrinsics": "calib/side_intrinsics.yaml", "extrinsics": "calib/side_extrinsics.yaml",
                 "approx_xyz_mm": [300.0, 400.0, 300.0], "height_max_mm": 150.0, "arm_radius_mm": 45.0,
                 "moved_max_px": 3.0, "moved_max_deg": 0.3}
# motion: who plans arm moves. driver: the driver's own move_p / move_l / move_j, as always. moveit: MoveIt plans
# collision-free paths (launch/moveit_plan.launch.py) and the arm layer validates and streams them (motion_plan.py).
MOTION_BACKENDS = ("driver", "moveit")
MOVEIT_DEFAULTS = {
    "namespace": "",                  # move_group's namespace; the sim's is "sim"
    "startup_wait_s": 20.0,           # how long tools wait for move_group at startup
    "planning_time_s": {"pilz": 1.0, "ompl": 2.0, "cartesian": 1.0},
    "ompl_planner": "RRTConnectkConfigDefault",
    "ompl_attempts": 3,               # OMPL tries (each up to planning_time_s.ompl); its smoothed result is sometimes
                                      # refused by MoveIt's own path check, and the next try usually isn't
    "velocity_margin": 0.8,           # MoveIt velocity scaling = speed_percent / 100 x this
    "accel_scale": 0.5,               # acceleration scaling = velocity scaling x this
    "max_joint_speed_deg_s": 286.5,   # joint speed at 100 %: agx_arm_moveit joint_limits.yaml (5 rad/s)
    "stream_hz": 100,                 # rate the trajectory is sent to the driver (/control/move_j)
    "track_error_max_deg": 5.0,       # the arm lagging the stream by more than this stops the move
    "cartesian_step_mm": 2.0,
    "collision_check_deg": 1.0,       # dense collision check: largest joint change between checked states
    "max_waypoint_step_deg": 2.0,     # validation: largest joint change between streamed samples
    "max_path_mm": 1500.0,            # validation: flange path length
    "max_path_joint_deg": 540.0,      # validation: summed joint travel
    "lin_path_ratio_max": 1.05,       # move_to: path length at most this x the straight distance
    "transfer_dip_mm": 10.0,          # travel_to: the crossing may not dip lower than this below the crossing height
    "plan_ttl_s": 30.0,               # an approved plan must start within this
    "start_tol_deg": 0.5,             # the arm must still be this close to the plan's start
}


def motion_cfg(cfg):
    """(backend, moveit settings with defaults)."""
    motion = cfg.get("motion") or {}
    moveit = {**MOVEIT_DEFAULTS, **(motion.get("moveit") or {})}
    moveit["planning_time_s"] = {**MOVEIT_DEFAULTS["planning_time_s"], **(moveit.get("planning_time_s") or {})}
    return motion.get("backend", "driver"), moveit


def _merge(base, over):
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _load(path):
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    base = data.pop("base", None)
    if base is not None:
        data = _merge(_load(path.parent / base), data)
    return data


def _cameras(cfg, fail):
    """camera: is the gripper camera. cameras.gripper may name it too, as long as the two agree."""
    cameras = cfg.get("cameras")
    if cameras is None:
        return
    if not isinstance(cameras, dict):
        fail("cameras must be a mapping (gripper, side)")
    gripper = cameras.get("gripper")
    if gripper is not None:
        if "camera" in cfg and cfg["camera"] != gripper:
            fail("camera and cameras.gripper are the same camera but differ: keep one of them")
        cfg["camera"] = gripper
    if "camera" in cfg:
        cameras["gripper"] = cfg["camera"]
    side = cameras.get("side")
    if side is None:
        return
    if not isinstance(side, dict):
        fail("cameras.side must be a mapping")
    unknown = set(side) - set(SIDE_DEFAULTS)
    if unknown:
        fail(f"cameras.side has unknown keys {sorted(unknown)}")
    merged = {**SIDE_DEFAULTS, **side}
    if merged["enabled"] and cfg.get("backend") == "ros" and not merged["device"]:
        fail("cameras.side is enabled but has no device: set its /dev/v4l/by-id/... path, or enabled: false")
    if len(merged["approx_xyz_mm"]) != 3:
        fail("cameras.side.approx_xyz_mm must be [x, y, z]")


def side_cfg(cfg):
    """The side camera's settings with defaults, or None when it's absent or disabled."""
    side = (cfg.get("cameras") or {}).get("side")
    if not side or not side.get("enabled"):
        return None
    return {**SIDE_DEFAULTS, **side}


def side_path(cfg, key):
    """cameras.side.<key> (intrinsics or extrinsics) as a path: a bare file name is in calib_dir."""
    value = {**SIDE_DEFAULTS, **((cfg.get("cameras") or {}).get("side") or {})}[key]
    return calib_path(cfg, value) if Path(value).parent == Path(".") else repo_path(value)


def _validate(cfg, path):
    def fail(msg):
        raise ValueError(f"{path}: {msg}")

    _cameras(cfg, fail)

    if cfg.get("backend") not in BACKENDS:
        fail(f"backend must be one of {BACKENDS}, got {cfg.get('backend')!r}")
    for section in ("arm", "safety"):
        if not isinstance(cfg.get(section), dict):
            fail(f"missing section '{section}'")
    box = cfg["safety"].get("flange_box_mm")
    if not isinstance(box, dict):
        fail("safety.flange_box_mm must map x/y/z to [min, max]")
    for axis in "xyz":
        if not (isinstance(box.get(axis), list) and len(box[axis]) == 2):
            fail(f"safety.flange_box_mm.{axis} must be [min, max] (null for unset)")
    for key in ("max_step_mm", "max_rotation_deg", "max_joint_step_deg"):
        if key not in cfg["safety"]:
            fail(f"missing safety.{key} (null for unset)")
    for key in ("move_timeout_s", "gripper_timeout_s"):
        if not isinstance(cfg["arm"].get(key), (int, float)):
            fail(f"arm.{key} must be a number")
    if (cfg.get("detect") or {}).get("mode", "color") not in DETECT_MODES:
        fail(f"detect.mode must be one of {DETECT_MODES}, got {cfg['detect']['mode']!r}")
    speeds = [cfg["arm"].get(key, value) for key, value in SPEED_PERCENT_DEFAULTS.items()]
    if not 0 < speeds[0] <= speeds[1] <= speeds[2] <= 100:
        fail(f"need 0 < arm.speed_percent_min <= speed_percent_default <= speed_percent_max <= 100, got {speeds}")
    motion = cfg.get("motion") or {}
    if not isinstance(motion, dict):
        fail("motion must be a mapping (backend, moveit, scene)")
    if motion.get("backend", "driver") not in MOTION_BACKENDS:
        fail(f"motion.backend must be one of {MOTION_BACKENDS}, got {motion.get('backend')!r}")
    unknown = set(motion.get("moveit") or {}) - set(MOVEIT_DEFAULTS)
    if unknown:
        fail(f"motion.moveit has unknown keys {sorted(unknown)}")
    model = cfg["arm"].get("model")
    if model not in MODELS:
        fail(f"arm.model must be one of {MODELS}, got {model!r}")
    entry = (cfg.get("models") or {}).get(model)
    if not isinstance(entry, dict) or "gripper_max_mm" not in entry or "closing_axis_flange" not in entry:
        fail(f"models.{model} needs gripper_max_mm and closing_axis_flange")
    if not 0 < entry["gripper_max_mm"] <= 100:  # the driver caps the gripper at 0.1 m
        fail(f"models.{model}.gripper_max_mm must be in (0, 100]")
    if cfg.get("scan_gripper_mm") is not None and cfg["scan_gripper_mm"] > entry["gripper_max_mm"]:
        fail(f"scan_gripper_mm {cfg['scan_gripper_mm']} exceeds the {model} gripper max {entry['gripper_max_mm']} mm")
    tool = cfg["arm"].get("firmware_tool_transform")
    if tool is not None and not (isinstance(tool, dict) and len(tool.get("xyz_mm", [])) == 3
                                 and len(tool.get("rpy_deg", [])) == 3):
        fail("arm.firmware_tool_transform must be null or {xyz_mm: [x, y, z], rpy_deg: [r, p, y]}")


def model_cfg(cfg):
    """The models: entry of the configured arm model (gripper_max_mm, closing_axis_flange)."""
    return cfg["models"][cfg["arm"]["model"]]


def read_config(path=DEFAULT_CONFIG):
    """A config file (following `base:`), checked, without touching the active kinematics model: for reading a
    setting while something else may be using the arm."""
    cfg = _load(path)
    _validate(cfg, path)
    return cfg


def load_config(path=DEFAULT_CONFIG):
    """Load a config file (following `base:`), check the sections the arm layer needs, and make
    arm.model the active kinematics model."""
    cfg = read_config(path)
    from . import kinematics
    arm = cfg["arm"]
    kinematics.set_model(arm["model"], arm.get("urdf_dir"), arm.get("firmware_tool_transform"))
    return cfg


def repo_path(path):
    """Resolve a path from the config: relative paths are relative to the repo root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def calib_path(cfg, name):
    """A file in the config's calib_dir (calib/ for the real arm, data/sim_calib/ in sim)."""
    return repo_path(cfg["calib_dir"]) / name


def load_yaml(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    return yaml.safe_load(path.read_text()) or {}


def load_scan_pose(cfg):
    """The scan pose saved by scripts/record_scan_pose.py."""
    path = calib_path(cfg, "scan_pose.yaml")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; jog to the scan pose and run scripts/record_scan_pose.py first")
    return load_yaml(path)


def save_yaml(path, data, header=""):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + yaml.safe_dump(data, sort_keys=False, default_flow_style=None))


def add_cli_args(parser):
    """Add --config and --backend, shared by every script."""
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                        help="config file (default: config/config.yaml; sim: config/sim.yaml)")
    parser.add_argument("--backend", choices=BACKENDS,
                        help="override the config's backend")
