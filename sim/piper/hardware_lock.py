"""Who may use the robot, as advisory file locks in data/ (gitignored). No ROS imports.

  hardware_lock()  the real arm. make_arm() holds it for every non-read-only ros arm, so the jog and
                   calibration scripts, a real-config stdio MCP server and the robot service exclude
                   each other. Read-only arms don't take it.
  service_lock()   a robot service mode is running. The service holds it exclusively; each stdio MCP
                   server holds it shared, so several of those can run together, but never alongside
                   a mode.

The kernel drops a flock when its process dies, so a crash can't leave one behind, and it works
between the host and a container that share the repo. The file's contents only say who holds it.
"""
import fcntl
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from .config import ROOT


class Busy(SystemExit):
    """Someone else holds a lock. A SystemExit, so a script exits with just this message, no traceback."""


class FileLock:
    def __init__(self, path, what, hint=""):
        self.path = Path(path)
        self.what = what
        self.hint = hint
        self._file = None

    def _describe(self):
        try:
            who = json.loads(self.path.read_text())
            return f"{who['program']} (pid {who['pid']}, since {who['since']})"
        except (OSError, ValueError, KeyError):
            return "another process"

    def acquire(self, program=None, shared=False):
        """Take the lock, or raise Busy naming the holder."""
        if self._file is not None:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+")
        try:
            fcntl.flock(handle, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            raise Busy(f"{self.what} is in use by {self._describe()}. {self.hint}".strip()) from None
        self._file = handle
        handle.seek(0)
        handle.truncate()
        json.dump({"program": program or Path(sys.argv[0] or "python").name, "pid": os.getpid(),
                   "since": datetime.now().isoformat(timespec="seconds")}, handle)
        handle.flush()
        return self

    def release(self):
        if self._file is not None:
            self._file.close()  # closing drops the flock
            self._file = None

    def holder(self):
        """A description of whoever holds it now, or None. Doesn't disturb a holder."""
        if self._file is not None:
            return "this process"
        if not self.path.exists():
            return None
        with open(self.path) as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                # A flock belongs to an open file, so another FileLock in this process (the service's arm, which the
                # setup wizard opened) looks like a stranger here. The pid it wrote says it is us.
                return "this process" if self._holder_pid() == os.getpid() else self._describe()
        return None

    def _holder_pid(self):
        try:
            return int(json.loads(self.path.read_text())["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            return None


def hardware_lock():
    path = os.environ.get("AGX_HARDWARE_LOCK") or ROOT / "data" / "robot_hardware.lock"
    return FileLock(path, "the arm", "Stop it first, or use read-only tools such as scripts/arm_state.py.")


def service_lock():
    path = os.environ.get("AGX_SERVICE_LOCK") or ROOT / "data" / "robot_service.lock"
    return FileLock(path, "the robot")
