"""The cameras: the gripper camera (the real USB webcam, or a simulated camera on the sim arm), and the optional fixed
side camera on a tripod (cameras.side).

All have K, dist, size and grab() -> BGR image. Gripper camera images are only meant to be taken at the saved scan
pose, so that camera is effectively fixed too.
"""
import os
import subprocess

import cv2
import numpy as np

from .config import ROOT, repo_path, side_cfg, side_path
from .sim_world import SimWorld
from .steps.camera_controls import environment, resolve

SETUP_SCRIPT = ROOT / "camera_setup.sh"
FLUSH_FRAMES = 5  # V4L2 keeps a few buffered frames; drop them so grab() is current


class CameraError(RuntimeError):
    """A camera that won't open or give a frame: unplugged, busy, or not offering the configured size."""


def load_intrinsics(path):
    """K (3x3), dist (5,) and (width, height) from an OpenCV YAML written by calib_intrinsics.py."""
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError(f"cannot read intrinsics {path}")
    K = fs.getNode("K").mat()
    dist = fs.getNode("dist").mat().ravel()
    size = (int(fs.getNode("width").real()), int(fs.getNode("height").real()))
    fs.release()
    return K, dist, size


class RealCamera:
    def __init__(self, config, need_intrinsics=True, section=None):
        """need_intrinsics=False opens a camera that has no calibration yet, for the setup wizard to capture one.
        section: the camera's settings (device, width, height, intrinsics, controls); default the gripper camera's."""
        cam = section if section is not None else config["camera"]
        self.device = cam["device"]
        self.size = (int(cam["width"]), int(cam["height"]))
        self.K, self.dist = None, None
        if need_intrinsics:
            self.K, self.dist, calib_size = load_intrinsics(repo_path(cam["intrinsics"]))
            if calib_size != self.size:
                raise ValueError(f"intrinsics are for {calib_size}, camera is set to {self.size}")

        self._controls = cam.get("controls")
        self.cap = self._open()

    def _open(self):
        # Resolved on every open: a replugged camera keeps its /dev/v4l/by-id name but may get another /dev/videoN,
        # and on a multi-sensor camera that name may now point at a sensor that isn't the colour one.
        path = resolve(self.device, self.size)
        cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise CameraError(f"cannot open camera {self.device} ({path})")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if actual != self.size:
            cap.release()
            raise CameraError(f"camera {self.device} ({path}) gave {actual}, wanted {self.size}")
        # Stream first: some webcams reset their controls when the resolution is set.
        ok, _ = cap.read()
        if not ok:
            cap.release()
            raise CameraError("failed to read the first frame")
        if SETUP_SCRIPT.exists():
            env = {**os.environ, **environment(self._controls)}
            subprocess.run(["bash", str(SETUP_SCRIPT), path], check=True, env=env)
        else:
            print(f"warning: {SETUP_SCRIPT} not found, camera controls not locked")
        return cap

    def _read(self):
        for _ in range(FLUSH_FRAMES):
            self.cap.grab()
        ok, frame = self.cap.read()
        return frame if ok else None

    def grab(self):
        frame = self._read()
        if frame is None:
            # Unplugged and plugged back in, most likely: open it again, once.
            self.cap.release()
            try:
                self.cap = self._open()
            except (RuntimeError, subprocess.CalledProcessError) as e:
                raise CameraError(f"frame grab failed, and reopening {self.device} failed: {e}") from e
            frame = self._read()
            if frame is None:
                raise CameraError(f"frame grab failed on {self.device}, even after reopening it")
        return frame

    def close(self):
        self.cap.release()


class SimCamera:
    """Renders what a camera mounted on the simulated gripper sees (config sim section)."""

    def __init__(self, config, arm, world=None):
        cam = config["camera"]
        self.arm = arm
        self.world = world if world is not None else SimWorld(config)
        self.size = (int(cam["width"]), int(cam["height"]))
        self.K, _, _ = load_intrinsics(repo_path(cam["intrinsics"]))
        self.dist = np.zeros(5)

    def pose(self):
        """Base -> camera transform (mm) at the arm's current pose."""
        st = self.arm.state()
        return self.world.camera_matrix(st.xyz_m, st.rpy_rad)

    def grab(self):
        st = self.arm.state()
        return self.world.render(self.world.camera_matrix(st.xyz_m, st.rpy_rad), self.K, self.size,
                                 flange=(st.xyz_m, st.rpy_rad), gripper_mm=st.gripper_width_m * 1000.0)

    def close(self):
        pass


class SimSideCamera:
    """The sim's tripod camera (sim.side_camera): a fixed view of the table and the arm."""

    def __init__(self, config, arm, world=None):
        self.arm = arm
        self.world = world if world is not None else SimWorld(config)
        if self.world.side is None:
            raise ValueError("the sim config has no sim.side_camera")
        self.K = self.world.side["K"]
        self.size = self.world.side["size"]
        self.dist = np.zeros(5)

    def grab(self):
        st = self.arm.state()
        gripper = 0.0 if st.gripper_width_m is None else st.gripper_width_m * 1000.0
        return self.world.render_side(self.world.side["T_wc"], self.K, self.size, flange=(st.xyz_m, st.rpy_rad),
                                      joints=st.joints_rad, gripper_mm=gripper)

    def close(self):
        pass


def side_section(config):
    """The side camera's settings as RealCamera takes them, with its intrinsics path resolved."""
    side = side_cfg(config)
    return {**side, "intrinsics": str(side_path(config, "intrinsics"))}


def make_side_camera(config, backend=None, arm=None, need_intrinsics=True):
    """The side camera, or None when cameras.side is off. The sim one renders sim.side_camera and shares the arm's world."""
    if side_cfg(config) is None:
        return None
    backend = backend or config["backend"]
    if backend == "sim":
        if arm is None:
            raise ValueError("the sim side camera needs the sim arm")
        return SimSideCamera(config, arm, getattr(arm, "world", None))
    return RealCamera(config, need_intrinsics=need_intrinsics, section=side_section(config))


def make_camera(config, backend=None, arm=None):
    """RealCamera or SimCamera; backend overrides config["backend"]. SimCamera needs the SimArm, and
    shares its world if it has one (GraspingSimArm)."""
    backend = backend or config["backend"]
    if backend == "sim":
        if arm is None:
            raise ValueError("SimCamera needs the sim arm")
        return SimCamera(config, arm, getattr(arm, "world", None))
    if backend == "ros":
        return RealCamera(config)
    raise ValueError(f"unknown backend {backend!r}, expected 'ros' or 'sim'")
