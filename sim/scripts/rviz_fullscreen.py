#!/usr/bin/env python3
"""Puts the sim RViz window into RViz's full-screen mode (its F11), which leaves only the 3D view: no panels, toolbar,
menu bar or status bar. Standard library only; libX11 and libXtst come with x11vnc.

  python3 scripts/rviz_fullscreen.py [--timeout 90]      (scripts/sim_viz.sh starts this on the container's noVNC display)

On noVNC the RViz window is the whole picture the GUI's 3D view shows, so its chrome only takes space from the robot.
RViz has no command-line option or config key for full screen, so this waits for the window, focuses it and presses
F11 through XTest. In the 3D view, F11 or Esc brings the panels back.
"""
import argparse
import ctypes
import sys
import time

TITLE_MARK = "sim.rviz"  # the window title includes the config file name once RViz has loaded it
XA_WINDOW = 33
REVERT_TO_PARENT = 2


def _x11():
    x11 = ctypes.cdll.LoadLibrary("libX11.so.6")
    xtst = ctypes.cdll.LoadLibrary("libXtst.so.6")
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XDefaultRootWindow.restype = ctypes.c_ulong
    x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
    x11.XInternAtom.restype = ctypes.c_ulong
    x11.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    x11.XGetWindowProperty.argtypes = [
        ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_void_p)]
    x11.XFree.argtypes = [ctypes.c_void_p]
    x11.XRaiseWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    x11.XSetInputFocus.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    x11.XFlush.argtypes = [ctypes.c_void_p]
    x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
    x11.XStringToKeysym.restype = ctypes.c_ulong
    x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
    x11.XKeysymToKeycode.restype = ctypes.c_ubyte
    x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    xtst.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
    return x11, xtst


def _property(x11, dpy, window, name, kind):
    """The property's raw bytes, or b"" if it isn't set."""
    actual_type, actual_format = ctypes.c_ulong(), ctypes.c_int()
    nitems, after, data = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_void_p()
    status = x11.XGetWindowProperty(dpy, window, x11.XInternAtom(dpy, name, False), 0, 1 << 16, False, kind,
                                    ctypes.byref(actual_type), ctypes.byref(actual_format), ctypes.byref(nitems),
                                    ctypes.byref(after), ctypes.byref(data))
    if status != 0 or not data.value:
        return b""
    try:
        # Format 32 items are C longs in memory, whatever the format says.
        size = nitems.value * {8: 1, 16: ctypes.sizeof(ctypes.c_short), 32: ctypes.sizeof(ctypes.c_long)}[actual_format.value]
        return ctypes.string_at(data.value, size)
    finally:
        x11.XFree(data)


def _find(x11, dpy, root):
    raw = _property(x11, dpy, root, b"_NET_CLIENT_LIST", XA_WINDOW)
    windows = (ctypes.c_ulong * (len(raw) // ctypes.sizeof(ctypes.c_ulong))).from_buffer_copy(raw)
    utf8 = x11.XInternAtom(dpy, b"UTF8_STRING", False)
    for window in windows:
        title = _property(x11, dpy, window, b"_NET_WM_NAME", utf8).decode("utf-8", "replace")
        if TITLE_MARK in title and "RViz" in title:
            return window
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--timeout", type=float, default=90.0, help="seconds to wait for the RViz window")
    args = parser.parse_args()

    x11, xtst = _x11()
    dpy = x11.XOpenDisplay(None)
    if not dpy:
        sys.exit("rviz_fullscreen: can't open the display")
    root = x11.XDefaultRootWindow(dpy)
    deadline = time.monotonic() + args.timeout
    window = None
    while window is None:
        if time.monotonic() > deadline:
            sys.exit("rviz_fullscreen: no sim RViz window appeared")
        time.sleep(0.5)
        window = _find(x11, dpy, root)
    time.sleep(1.5)  # let RViz finish laying out the config before its full-screen toggle

    f11 = x11.XKeysymToKeycode(dpy, x11.XStringToKeysym(b"F11"))
    x11.XRaiseWindow(dpy, window)
    x11.XSetInputFocus(dpy, window, REVERT_TO_PARENT, 0)
    x11.XSync(dpy, False)
    time.sleep(0.3)
    xtst.XTestFakeKeyEvent(dpy, f11, True, 0)
    xtst.XTestFakeKeyEvent(dpy, f11, False, 0)
    x11.XFlush(dpy)
    print("rviz_fullscreen: sim RViz is full screen", file=sys.stderr)


if __name__ == "__main__":
    main()
