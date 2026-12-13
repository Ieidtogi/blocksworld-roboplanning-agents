#!/usr/bin/env bash
# Container start. AGX_DISPLAY picks the display:
#   novnc  Xvfb + openbox + x11vnc + websockify, in the browser at port 6080 (default)
#   x11    the host's X server, through DISPLAY and /tmp/.X11-unix (compose.x11.yaml); nothing to start
#   none   no display (tests)
# None of this has a password, so it must stay on localhost: x11vnc only ever listens on 127.0.0.1, and
# AGX_NOVNC_LISTEN must be 127.0.0.1 with host networking, where Docker can't restrict the port. In the
# sim profile it is 0.0.0.0 inside the container, and compose publishes it on 127.0.0.1 only.
set -e

VNC_PORT=5909  # not 5900: with host networking this shares the host's ports

if [ "${AGX_DISPLAY:-novnc}" = "novnc" ]; then
    export DISPLAY="${DISPLAY:-:99}"
    export XDG_RUNTIME_DIR=/tmp/agx-runtime
    mkdir -p "$XDG_RUNTIME_DIR"
    chmod 700 "$XDG_RUNTIME_DIR"
    rm -f "/tmp/.X${DISPLAY#:}-lock"

    Xvfb "$DISPLAY" -screen 0 "${AGX_SCREEN:-1600x1000x24}" +extension GLX +render -noreset -nolisten tcp \
        >/tmp/xvfb.log 2>&1 &
    for _ in $(seq 1 50); do
        xdpyinfo >/dev/null 2>&1 && break
        sleep 0.1
    done
    openbox >/tmp/openbox.log 2>&1 &
    x11vnc -display "$DISPLAY" -localhost -rfbport "$VNC_PORT" -nopw -forever -shared -noxdamage -quiet \
        >/tmp/x11vnc.log 2>&1 &
    # Being on localhost isn't enough: any web page can open a WebSocket here, so insist on our own origin.
    websockify --web /usr/share/novnc --auth-plugin websockify.auth_plugins.ExpectOrigin \
        --auth-source "http://127.0.0.1:6080 http://localhost:6080" \
        "${AGX_NOVNC_LISTEN:-127.0.0.1}:6080" "127.0.0.1:$VNC_PORT" >/tmp/websockify.log 2>&1 &
fi

exec "$@"
