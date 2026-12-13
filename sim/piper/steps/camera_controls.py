"""Finding cameras and setting their controls, with v4l2-ctl. Control names differ between webcams, so what's offered
comes from the camera. camera_setup.sh applies the values from camera.controls when a camera is opened."""
import os
import re
import subprocess
from pathlib import Path

ENV_NAMES = {"power_line_frequency": "AGX_CAM_POWER_LINE", "exposure_time_absolute": "AGX_CAM_EXPOSURE", "gain": "AGX_CAM_GAIN",
             "backlight_compensation": "AGX_CAM_BACKLIGHT", "white_balance_temperature": "AGX_CAM_WB"}
SLIDERS = ("exposure_time_absolute", "gain", "white_balance_temperature")
LOCKED = {"auto_exposure": 1, "white_balance_automatic": 0}
LINE = re.compile(r"^\s*(\w+)\s+0x\w+\s+\((\w+)\)\s*:\s*(.*)$")


def environment(controls):
    """Environment for camera_setup.sh."""
    return {ENV_NAMES[k]: str(v) for k, v in (controls or {}).items() if k in ENV_NAMES}


def list_devices(folder="/dev/v4l/by-id"):
    """Video capture devices by stable name: the -index0 node of each camera."""
    path = Path(folder)
    if not path.is_dir():
        return []
    return sorted(str(p) for p in path.iterdir() if p.name.endswith("video-index0"))


# Colour capture formats. A depth camera's other nodes (GREY infrared, Z16 depth, CNF4 confidence) aren't.
COLOUR_FORMATS = {"YUYV", "MJPG", "UYVY", "RGB3", "BGR3", "NV12", "YU12", "YV12", "RGBP"}
SYSFS = Path("/sys/class/video4linux")


def parse_formats(text):
    """{fourcc: {(w, h), ...}} from `v4l2-ctl --list-formats-ext`."""
    formats, current = {}, None
    for line in text.splitlines():
        fourcc = re.search(r"\[\d+\]:\s*'(\w+)\s*'", line)
        if fourcc:
            current = formats.setdefault(fourcc.group(1), set())
        size = re.search(r"Size:\s*\w+\s+(\d+)x(\d+)", line)
        if size and current is not None:
            current.add((int(size.group(1)), int(size.group(2))))
    return formats


def _usb_device(node, sysfs=SYSFS):
    """The sysfs USB device a /dev/videoN belongs to (its interface's parent), or None."""
    try:
        return (sysfs / Path(node).name / "device").resolve(strict=True).parent
    except OSError:
        return None


def resolve(device, size=None, run=subprocess.run, sysfs=SYSFS):
    """The /dev/videoN to open for a camera named by /dev/v4l/by-id/...-video-index0.

    A camera with several sensors on one USB device (an Intel RealSense: colour, infrared, depth) gives each its own
    video-index0 node, and they share one by-id name: whichever the kernel registered last wins, so after a replug
    the name can point at the infrared node. So: of that USB device's nodes, the one with a colour format (at
    size, if given), the named node first. Listing formats works while another process streams from a node.
    Falls back to the named node, so an unplugged or unusual camera fails where it's opened, as before."""
    path = os.path.realpath(device)
    usb = _usb_device(path, sysfs)
    if usb is None:
        return path
    try:
        siblings = sorted((p.name for p in sysfs.iterdir() if p.name.startswith("video") and _usb_device(p.name, sysfs) == usb),
                          key=lambda name: int(name[5:]) if name[5:].isdigit() else 1 << 30)
    except OSError:
        return path
    folder = os.path.dirname(path)
    candidates = [path] + [os.path.join(folder, n) for n in siblings if os.path.join(folder, n) != path]
    for node in candidates:
        try:
            done = run(["v4l2-ctl", "-d", node, "--list-formats-ext"], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        if done.returncode != 0:
            continue
        sizes = [s for fourcc, found in parse_formats(done.stdout).items() if fourcc in COLOUR_FORMATS for s in found]
        if sizes and (size is None or tuple(size) in sizes):
            return node
    return path


def parse_controls(text):
    """{name: {min, max, step, value}} from `v4l2-ctl -l`, for integer controls; menus and booleans give value alone."""
    found = {}
    for line in text.splitlines():
        match = LINE.match(line)
        if not match:
            continue
        name, _kind, rest = match.groups()
        fields = dict(re.findall(r"(\w+)=(-?\d+)", rest))
        found[name] = {k: int(fields[k]) for k in ("min", "max", "step", "value") if k in fields}
    return found


def read_controls(device, run=subprocess.run):
    done = run(["v4l2-ctl", "-d", resolve(device, run=run), "-l"], capture_output=True, text=True, timeout=10)
    return parse_controls(done.stdout) if done.returncode == 0 else {}


def set_control(device, name, value, run=subprocess.run):
    done = run(["v4l2-ctl", "-d", resolve(device, run=run), f"--set-ctrl={name}={int(value)}"], capture_output=True, text=True, timeout=10)
    return done.returncode == 0, done.stderr.strip()


def lock_check(controls, wanted):
    """rows of (label, value, level): auto modes off, and each saved value read back from the camera."""
    rows = []
    for name, expected in LOCKED.items():
        value = controls.get(name, {}).get("value")
        rows.append((name, value, "pass" if value == expected else "fail" if value is not None else "warn"))
    for name in SLIDERS:
        value = controls.get(name, {}).get("value")
        if name in (wanted or {}):
            rows.append((name, value, "pass" if value == wanted[name] else "fail" if value is not None else "warn"))
    return rows


def video_gid_ok(device):
    """Can this process open the device? A plain permission check, before trying the camera."""
    return os.access(device, os.R_OK | os.W_OK)
