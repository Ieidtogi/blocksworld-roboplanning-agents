"""Live view of the simulation in RViz. Everything is published under /sim/, localhost only.

  /sim/feedback/joint_states  sensor_msgs/JointState, joint1..joint6 (rad) + "gripper" width (m),
                              the driver's /feedback/joint_states format, 30 Hz
  /sim/markers                visualization_msgs/MarkerArray in frame "world" (the URDF root): table,
                              board, objects at their true poses, fingertip, camera view frustum, 10 Hz
  /sim/camera/image_raw       sensor_msgs/Image bgr8, the gripper camera render, 5 Hz

Open RViz with scripts/sim_viz.sh, then run a sim script with --viz (or AGX_PIPER_SIM_VIZ=1); that also
switches the sim arm to realtime moves so the motion is visible.
"""
import os
import sys
import threading

import numpy as np
from scipy.spatial.transform import Rotation as R

JOINT_TOPIC = "/sim/feedback/joint_states"
MARKER_TOPIC = "/sim/markers"
IMAGE_TOPIC = "/sim/camera/image_raw"
FRAME = "world"  # root link of the agx_arm_urdf models, fixed to base_link (identity)
TABLE_SIZE_M = (0.8, 0.9)
TABLE_CENTER_M = (0.32, 0.0)


def viz_requested(args=None):
    """True if --viz was given or AGX_PIPER_SIM_VIZ is set to 1/true/yes/on."""
    if getattr(args, "viz", False):
        return True
    return os.environ.get("AGX_PIPER_SIM_VIZ", "0").strip().lower() in ("1", "true", "yes", "on")


def add_viz_arg(parser):
    parser.add_argument("--viz", action="store_true",
                        help="sim only: realtime moves and live RViz topics under /sim/ (open RViz with "
                             "scripts/sim_viz.sh); same as AGX_PIPER_SIM_VIZ=1")


def setup_viz(cfg, backend, requested):
    """Switch the sim arm config to realtime moves when viz is requested; True if viz should start.

    Call before the arm is built. With a non-sim backend it prints a note and does nothing."""
    if not requested:
        return False
    if backend != "sim":
        print("note: --viz / AGX_PIPER_SIM_VIZ only applies to the sim backend; ignored", file=sys.stderr)
        return False
    if not cfg.get("sim"):
        print("note: --viz needs a config with a sim: section (config/sim.yaml or config/sim_agent.yaml); "
              "ignored", file=sys.stderr)
        return False
    cfg["sim"]["realtime"] = True
    return True


def _quat(rotation):
    x, y, z, w = rotation.as_quat()
    return float(x), float(y), float(z), float(w)


class SimVisualizer:
    def __init__(self, config, arm, camera=None, joint_hz=30.0, marker_hz=10.0, image_hz=5.0):
        os.environ["ROS_LOCALHOST_ONLY"] = "1"  # read by rcl at init: the sim stays on this machine
        import rclpy
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import Image, JointState
        from visualization_msgs.msg import Marker, MarkerArray

        from .camera import SimCamera

        self._msgs = {"Image": Image, "JointState": JointState, "Marker": Marker, "MarkerArray": MarkerArray}
        self.arm = arm
        self.camera = camera if camera is not None else SimCamera(config, arm, getattr(arm, "world", None))
        self.world = self.camera.world
        self._rclpy = rclpy
        self._context = rclpy.Context()
        rclpy.init(context=self._context, signal_handler_options=SignalHandlerOptions.NO)
        node = self._node = Node("agx_piper_sim_viz", context=self._context)
        self._joint_pub = node.create_publisher(JointState, JOINT_TOPIC, 10)
        self._marker_pub = node.create_publisher(MarkerArray, MARKER_TOPIC, 10)
        self._image_pub = node.create_publisher(Image, IMAGE_TOPIC, 2)
        # One callback group per timer, so the slow image render doesn't hold up the joint states.
        for hz, fn in ((joint_hz, self._publish_joints), (marker_hz, self._publish_markers),
                       (image_hz, self._publish_image)):
            node.create_timer(1.0 / hz, fn, callback_group=MutuallyExclusiveCallbackGroup())
        self._executor = MultiThreadedExecutor(num_threads=3, context=self._context)
        self._executor.add_node(node)
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self):
        from rclpy.executors import ExternalShutdownException, ShutdownException
        try:
            self._executor.spin()
        except (ExternalShutdownException, ShutdownException):
            pass

    def close(self):
        self._executor.shutdown()
        self._thread.join(timeout=2.0)
        self._node.destroy_node()
        if self._context.ok():
            self._rclpy.shutdown(context=self._context)

    def _stamp(self):
        return self._node.get_clock().now().to_msg()

    # Joint states.

    def _publish_joints(self):
        st = self.arm.state()
        msg = self._msgs["JointState"]()
        msg.header.stamp = self._stamp()
        msg.name = [f"joint{i}" for i in range(1, 7)] + ["gripper"]
        msg.position = [float(q) for q in st.joints_rad] + [float(st.gripper_width_m or 0.0)]
        msg.velocity = [0.0] * 7
        msg.effort = [0.0] * 6 + [float(st.gripper_force_n or 0.0)]
        self._joint_pub.publish(msg)

    # Markers.

    def _marker(self, mid, ns, mtype, color, stamp):
        m = self._msgs["Marker"]()
        m.header.frame_id = FRAME
        m.header.stamp = stamp
        m.ns, m.id, m.type, m.action = ns, mid, mtype, self._msgs["Marker"].ADD
        m.pose.orientation.w = 1.0
        m.color.r, m.color.g, m.color.b, m.color.a = color
        return m

    @staticmethod
    def _box(m, center_m, rotation, size_m):
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in center_m)
        q = _quat(rotation)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = q
        m.scale.x, m.scale.y, m.scale.z = (float(v) for v in size_m)
        return m

    def _publish_markers(self):
        Marker = self._msgs["Marker"]
        from geometry_msgs.msg import Point
        st = self.arm.state()
        stamp = self._stamp()
        w = self.world
        markers = []
        table = self._marker(0, "table", Marker.CUBE, (0.82, 0.82, 0.8, 1.0), stamp)
        table_z = w.table_z / 1000.0  # blocksworld: the table top may sit below the arm base (pedestal)
        markers.append(self._box(table, (*TABLE_CENTER_M, table_z - 0.005), R.identity(), (*TABLE_SIZE_M, 0.01)))

        slab = self._marker(1, "board", Marker.CUBE, (0.97, 0.97, 0.97, 1.0), stamp)
        squares = self._marker(2, "board", Marker.CUBE_LIST, (0.05, 0.05, 0.05, 1.0), stamp)
        if w.board_present:
            w_mm, h_mm = w.board_size_mm()
            border = 12.0
            center = w.board_center / 1000.0
            markers.append(self._box(slab, (center[0], center[1], center[2] / 2), w.board_rot,
                                     ((w_mm + 2 * border) / 1000, (h_mm + 2 * border) / 1000, max(center[2], 0.001))))
            # Black squares, in the board's own frame (marker posed at the board center).
            nx, ny = w.pattern
            sq = w.square
            self._box(squares, (center[0], center[1], center[2] + 0.0005), w.board_rot, (sq / 1000, sq / 1000, 0.001))
            squares.points = [Point(x=(-w_mm / 2 + (a + 0.5) * sq) / 1000, y=(-h_mm / 2 + (b + 0.5) * sq) / 1000, z=0.0)
                              for a in range(nx + 1) for b in range(ny + 1) if (a + b) % 2 == 0]
            markers.append(squares)
        else:
            for m in (slab, squares):
                m.action = Marker.DELETE
                markers.append(m)

        flange = (st.xyz_m, st.rpy_rad)
        held = w.held_name()
        for i, obj in enumerate(w.object_poses(*flange)):
            color = (0.95, 0.45, 0.1, 1.0) if obj.name == held else (*(v / 255.0 for v in obj.color_rgb), 1.0)
            m = self._marker(10 + i, "objects", Marker.CUBE, color, stamp)
            L, W, H = obj.dims
            markers.append(self._box(m, (obj.center[0] / 1000, obj.center[1] / 1000, (obj.z + H / 2) / 1000),
                                     R.from_euler("z", obj.yaw, degrees=True), (L / 1000, W / 1000, H / 1000)))

        tip = w.fingertip_world(*flange) / 1000.0
        sphere = self._marker(3, "fingertip", Marker.SPHERE, (0.9, 0.1, 0.1, 1.0), stamp)
        markers.append(self._box(sphere, tip, R.identity(), (0.008, 0.008, 0.008)))

        frustum = self._marker(4, "camera", Marker.LINE_LIST, (0.1, 0.8, 0.9, 1.0), stamp)
        frustum.scale.x = 0.002
        T = w.camera_matrix(*flange)
        origin = T[:3, 3] / 1000.0
        K = self.camera.K
        width, height = self.camera.size
        corners = []
        for u, v in ((0, 0), (width, 0), (width, height), (0, height)):
            ray = T[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
            t = -origin[2] / ray[2] if ray[2] < -1e-6 else 0.3 / np.linalg.norm(ray)
            corners.append(origin + t * ray)
        pts = []
        for i, c in enumerate(corners):
            pts += [origin, c, c, corners[(i + 1) % 4]]
        frustum.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in pts]
        markers.append(frustum)

        msg = self._msgs["MarkerArray"]()
        msg.markers = markers
        self._marker_pub.publish(msg)

    # Camera image.

    def _publish_image(self):
        st = self.arm.state()
        flange = (st.xyz_m, st.rpy_rad)
        img = self.world.render(self.world.camera_matrix(*flange), self.camera.K, self.camera.size,
                                flange=flange, gripper_mm=(st.gripper_width_m or 0.0) * 1000.0, noise=False)
        msg = self._msgs["Image"]()
        msg.header.stamp = self._stamp()
        msg.header.frame_id = "sim_camera"
        msg.height, msg.width = img.shape[:2]
        msg.encoding = "bgr8"
        msg.is_bigendian = 0
        msg.step = img.shape[1] * 3
        msg.data = img.tobytes()
        self._image_pub.publish(msg)
