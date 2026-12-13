"""Simulated table, chessboard, objects and fingers seen by SimCamera, simple grasp physics, and the
ground truth the sim shortcuts (--auto-touch, --auto, sim tcp_check / validate) use.

Objects stack: a released object rests on the highest object under its footprint, a held object pressed onto another
slides up between the fingers instead of passing through it, and whatever is stacked on a picked object moves with it.
There is no tipping: an object stays level and rests on anything its footprint overlaps.

World = robot base frame, in mm. Flange poses come in the arm's units (m, rad).
The table is the plane z = 0; the board's top surface is at z = board.thickness_mm.
Objects in the config are given in the table frame (geometry.py), which in the sim is the world
xy minus the true fingertip offset at the straight-down scan orientation.
"""
import copy
import math
import threading

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from .config import side_cfg
from .sim_arm import SimArm

TEXTURE_PX_PER_MM = 8
BORDER_MM = 12  # white margin printed around the squares
SUPERSAMPLE = 2  # render at 2x and downsample, so edges are anti-aliased
TABLE_GREY, WHITE, BLACK, FINGER_GREY, OBJECT_GREY = 205.0, 238.0, 28.0, 45.0, 32.0
SIDE_SHADE = 0.75  # side faces of an object are this much darker than its top face
GRASP_ALIGN_DEG = 20.0  # closing axis must be this close to one of the object's horizontal axes
# The side camera's view: a table with a faint grain (so a moved camera can be registered), a wall behind it, the arm.
SIDE_TABLE_MM = ((-300.0, 900.0), (-550.0, 700.0))  # x, y extent of the table top (world)
SIDE_WALL_Y_MM, SIDE_WALL_Z_MM = -650.0, (-200.0, 900.0)
SIDE_PX_PER_MM = 1.0
BACKGROUND_GREY, ARM_GREY = 95.0, 58.0
FOAM_SQUEEZE_MM = 1.0  # a held object reads this much narrower than it is
OVERLAP_MM2 = 1.0  # footprints that share more area than this touch when stacked
RESTING_MM = 0.5  # an object whose bottom is this close to another's top is resting on it


def pose_matrix(xyz_mm, rotation):
    T = np.eye(4)
    T[:3, :3] = rotation.as_matrix()
    T[:3, 3] = xyz_mm
    return T


def flange_matrix(xyz_m, rpy_rad):
    """Base -> flange transform in mm."""
    return pose_matrix(np.asarray(xyz_m, dtype=float) * 1000.0, R.from_euler("xyz", rpy_rad))


def touch_error(rng, radius_mm):
    """Random offset inside a ball of radius_mm: a simulated touch that is off by at most that much."""
    direction = rng.normal(size=3)
    return direction / np.linalg.norm(direction) * radius_mm * rng.uniform() ** (1 / 3)


def _angle_deg(v):
    return math.degrees(math.atan2(v[1], v[0]))


def _yaw_matrix(yaw_deg):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([[c, -s], [s, c]])


def _overlaps(a, b):
    """True if the footprints of objects a and b overlap."""
    area, _ = cv2.intersectConvexConvex(a.vertices()[:4, :2].astype(np.float32), b.vertices()[:4, :2].astype(np.float32))
    return area > OVERLAP_MM2


class SimObject:
    """A box on the table (world frame): footprint center, long-axis yaw, dims L x W x H, bottom z,
    color_rgb (default black)."""

    def __init__(self, name, dims_mm, center_mm, yaw_deg, z_mm=0.0, color_rgb=None):
        self.name = name
        self.dims = np.asarray(dims_mm, dtype=float)
        self.center = np.asarray(center_mm, dtype=float)
        self.yaw = float(yaw_deg)
        self.z = float(z_mm)
        self.color_rgb = tuple(float(v) for v in (color_rgb or (OBJECT_GREY,) * 3))

    def vertices(self):
        L, W, H = self.dims
        c, s = math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))
        pts = []
        for dz in (0.0, H):
            for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
                dx, dy = a * L / 2, b * W / 2
                pts.append([self.center[0] + c * dx - s * dy, self.center[1] + s * dx + c * dy, self.z + dz])
        return np.array(pts)


class SimWorld:
    def __init__(self, config):
        sim, board = config["sim"], config["board"]
        self.pattern = tuple(board["inner_corners"])
        self.square = float(board["square_mm"])
        self.thickness = float(board["thickness_mm"] or 0.0)
        mount = sim["camera_mount"]
        self.T_fc = pose_matrix(mount["xyz_mm"], R.from_euler("xyz", mount["rpy_deg"], degrees=True))
        self.fingertip = np.asarray(sim["fingertip_mm"], dtype=float)
        pose = sim["board_pose"]
        self.board_center = np.array([*pose["center_mm"], self.thickness], dtype=float)
        self.board_rot = R.from_euler("z", pose["yaw_deg"], degrees=True)
        self.board_present = bool(sim.get("board_present", True))
        self.fingers = sim["fingers"]
        self.closing_axis = np.asarray(config["models"][config["arm"]["model"]]["closing_axis_flange"], dtype=float)
        self.noise = float(sim.get("noise_sigma", 0.0))
        self.rng = np.random.default_rng(sim.get("seed", 0))
        down = R.from_euler("xyz", config.get("scan_pose", {}).get("rpy_deg", [180, 0, 180]), degrees=True)
        self.table_offset = self.tcp_xy_offset(down)  # world xy = table xy + this
        # blocksworld: the table top's height in the base frame (the arm may stand on a pedestal), and each object's
        # z_mm (its bottom above the table), so a scene can start with stacked towers.
        self.table_z = float(sim.get("table_z_mm", 0.0))
        self.objects = [SimObject(o.get("name", f"object{i + 1}"), o["dims_mm"],
                                  np.asarray(o["xy_mm"], dtype=float) + self.table_offset, o["yaw_deg"],
                                  z_mm=self.table_z + float(o.get("z_mm", 0.0)), color_rgb=o.get("color_rgb"))
                        for i, o in enumerate(sim.get("objects") or [])]
        self.held = None  # dict(obj, offset_f, dz, rel_yaw, width, riders) while an object is in the gripper
        self.lock = threading.RLock()  # the visualizer thread reads objects while tools move them
        self._texture, self._tex_to_plane = self._make_texture()
        self.side = None  # the tripod camera: {T_wc, K, size}, from sim.side_camera
        side = sim.get("side_camera")
        if side:
            self.side = side_camera_truth(side)
        self._side_rng = np.random.default_rng(sim.get("seed", 0) + 1)  # its own noise, so the gripper camera's is as before
        self._side_background = {}
        self._side_textures = None
        self._arm_tip = self.fingertip

    # Geometry.

    def board_size_mm(self):
        nx, ny = self.pattern
        return (nx + 1) * self.square, (ny + 1) * self.square

    def plane_to_world(self, xy_mm):
        """Board-plane point (mm from the pattern center, x along the long side) -> world mm."""
        xy = np.atleast_2d(np.asarray(xy_mm, dtype=float))
        pts = np.column_stack([xy, np.zeros(len(xy))])
        return self.board_center + self.board_rot.apply(pts)

    def corners_world(self):
        """Inner corners in world mm (N x 3), in one of OpenCV's two possible numberings."""
        nx, ny = self.pattern
        grid = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2).astype(float)
        return self.plane_to_world((grid - [(nx - 1) / 2, (ny - 1) / 2]) * self.square)

    def camera_matrix(self, flange_xyz_m, flange_rpy_rad):
        """Base -> camera transform (mm) for a flange pose."""
        return flange_matrix(flange_xyz_m, flange_rpy_rad) @ self.T_fc

    def fingertip_world(self, flange_xyz_m, flange_rpy_rad):
        """True closed-fingertip center (world mm) for a flange pose."""
        return (flange_matrix(flange_xyz_m, flange_rpy_rad) @ np.append(self.fingertip, 1.0))[:3]

    def flange_for_fingertip(self, point_mm, rotation):
        """Flange position (mm) that puts the true fingertip on point_mm with orientation rotation."""
        return np.asarray(point_mm, dtype=float) - rotation.apply(self.fingertip)

    def tcp_xy_offset(self, rotation):
        """True horizontal fingertip offset from the flange axis (base frame, mm) at an orientation."""
        return rotation.apply(self.fingertip)[:2]

    def world_to_table(self, xy_mm):
        return np.asarray(xy_mm, dtype=float)[:2] - self.table_offset

    @staticmethod
    def project(points_mm, T_wc, K):
        """Pixels of world points (N x 2), zero distortion."""
        T_cw = np.linalg.inv(T_wc)
        rvec = cv2.Rodrigues(T_cw[:3, :3])[0]
        px, _ = cv2.projectPoints(np.asarray(points_mm, dtype=float), rvec, T_cw[:3, 3], K, np.zeros(5))
        return px.reshape(-1, 2)

    def match_corners(self, detected_px, T_wc, K):
        """True world point of each detected corner, matched by nearest projected pixel."""
        truth = self.corners_world()
        proj = self.project(truth, T_wc, K)
        d = np.linalg.norm(np.asarray(detected_px)[:, None, :] - proj[None, :, :], axis=2)
        return truth[np.argmin(d, axis=1)]

    # Gripper and grasping.

    def _gripper_frame(self, flange_xyz_m, flange_rpy_rad):
        """Fingertip (world mm), horizontal closing axis c and finger axis f (unit vectors)."""
        c = R.from_euler("xyz", flange_rpy_rad).apply(self.closing_axis)
        c = np.array([c[0], c[1], 0.0]) / np.linalg.norm(c[:2])
        f = np.array([-c[1], c[0], 0.0])
        return self.fingertip_world(flange_xyz_m, flange_rpy_rad), c, f

    def object_poses(self, flange_xyz_m=None, flange_rpy_rad=None):
        """Objects with the held one placed in the gripper (needs the flange pose if one is held)."""
        with self.lock:
            if self.held is None or flange_xyz_m is None:
                return list(self.objects)
            tip, c, f = self._gripper_frame(flange_xyz_m, flange_rpy_rad)
            h, obj = self.held, self.held["obj"]
            obj.center = tip[:2] + h["offset_f"] * f[:2]
            obj.z = tip[2] + h["dz"]
            obj.yaw = _angle_deg(c) + h["rel_yaw"]
            support = self._support_z(obj, h["riders"])
            if obj.z < support:  # pressed onto another object: it slides up between the fingers
                h["dz"] += support - obj.z
                obj.z = support
            self._carry(obj, h["riders"])
            return list(self.objects)

    def _support_z(self, obj, riders=()):
        """Height obj would rest at: the highest top under its footprint (not counting the objects riding on it), or the
        table."""
        riding = [r[0] for r in riders]
        tops = [o.z + o.dims[2] for o in self.objects
                if o is not obj and not any(o is r for r in riding) and _overlaps(o, obj)]
        return max([self.table_z, *tops])  # blocksworld: the table is at table_z, not 0

    def _stacked_on(self, obj):
        """The objects resting on obj, and on those in turn, each with its pose in obj's frame (xy, yaw, z)."""
        found, todo = [], [obj]
        while todo:
            base = todo.pop()
            for o in self.objects:
                if o is obj or any(o is r[0] for r in found):
                    continue
                if abs(o.z - (base.z + base.dims[2])) <= RESTING_MM and _overlaps(o, base):
                    local = _yaw_matrix(-obj.yaw) @ (o.center - obj.center)
                    found.append((o, local, o.yaw - obj.yaw, o.z - obj.z))
                    todo.append(o)
        return found

    @staticmethod
    def _carry(obj, riders):
        """Put the riders back on obj after it moved."""
        for o, local, rel_yaw, dz in riders:
            o.center = obj.center + _yaw_matrix(obj.yaw) @ local
            o.yaw = obj.yaw + rel_yaw
            o.z = obj.z + dz

    def _graspable(self, obj, tip, c, f, opening_mm):
        """(width along the closing axis, offset along f, rel_yaw) if the fingers would grip obj."""
        L, W, H = obj.dims
        if not obj.z <= tip[2] <= obj.z + H:
            return None
        long_axis = np.array([math.cos(math.radians(obj.yaw)), math.sin(math.radians(obj.yaw)), 0.0])
        short_axis = np.array([-long_axis[1], long_axis[0], 0.0])
        for axis, w_c, w_f, rel_yaw in ((long_axis, L, W, 0.0), (short_axis, W, L, 90.0)):
            if math.degrees(math.acos(min(1.0, abs(float(c @ axis))))) > GRASP_ALIGN_DEG:
                continue
            d = np.append(tip[:2] - obj.center, 0.0)
            if w_c < opening_mm and abs(d @ f) <= w_f / 2 and abs(d @ c) + w_c / 2 <= opening_mm / 2:
                return w_c, float(d @ f), rel_yaw
        return None

    def gripper_command(self, flange_xyz_m, flange_rpy_rad, current_mm, target_mm):
        """Apply a gripper command; returns the width the fingers end up at (mm)."""
        with self.lock:
            return self._gripper_command(flange_xyz_m, flange_rpy_rad, current_mm, target_mm)

    def _gripper_command(self, flange_xyz_m, flange_rpy_rad, current_mm, target_mm):
        if self.held is not None:
            if target_mm > self.held["width"]:  # opened wider than the object: it drops onto whatever is under it
                self.object_poses(flange_xyz_m, flange_rpy_rad)
                obj, riders = self.held["obj"], self.held["riders"]
                obj.z = self._support_z(obj, riders)
                self._carry(obj, riders)
                self.held = None
                return target_mm
            return self.held["width"] - FOAM_SQUEEZE_MM
        if target_mm >= current_mm:
            return target_mm
        tip, c, f = self._gripper_frame(flange_xyz_m, flange_rpy_rad)
        for obj in sorted(self.objects, key=lambda o: np.linalg.norm(o.center - tip[:2])):
            grasp = self._graspable(obj, tip, c, f, current_mm)
            if grasp is None or target_mm >= grasp[0]:
                continue
            width, offset_f, rel_yaw = grasp
            self.held = {"obj": obj, "offset_f": offset_f, "dz": obj.z - tip[2], "rel_yaw": rel_yaw, "width": width,
                         "riders": self._stacked_on(obj)}
            return width - FOAM_SQUEEZE_MM
        return target_mm

    def held_name(self):
        return None if self.held is None else self.held["obj"].name

    # Rendering.

    def _make_texture(self):
        """Board image (squares + white border) and the texture-pixel -> board-plane-mm matrix."""
        w_mm, h_mm = self.board_size_mm()
        half_w, half_h = w_mm / 2 + BORDER_MM, h_mm / 2 + BORDER_MM
        s = TEXTURE_PX_PER_MM
        cols, rows = int(round(2 * half_w * s)), int(round(2 * half_h * s))
        # Pixel centers: x = (u + 0.5) / s - half_w.
        x = (np.arange(cols) + 0.5) / s - half_w
        y = (np.arange(rows) + 0.5) / s - half_h
        a = np.floor((x + w_mm / 2) / self.square).astype(int)
        b = np.floor((y + h_mm / 2) / self.square).astype(int)
        nx, ny = self.pattern
        inside = (a[None, :] >= 0) & (a[None, :] <= nx) & (b[:, None] >= 0) & (b[:, None] <= ny)
        black = inside & ((a[None, :] + b[:, None]) % 2 == 0)
        texture = np.where(black, BLACK, WHITE).astype(np.float32)
        tex_to_plane = np.array([[1 / s, 0, 0.5 / s - half_w], [0, 1 / s, 0.5 / s - half_h], [0, 0, 1]])
        return texture, tex_to_plane

    def finger_rects(self, width_mm, size):
        """The two finger rectangles (x, y, w, h) in the image for a gripper opening."""
        f = self.fingers
        gap = width_mm / 2 * f["px_per_mm"]
        top, fw, cu = int(f["top_px"]), int(f["width_px"]), float(f["center_u"])
        h = size[1] - top
        return [(int(round(cu - gap - fw)), top, fw, h), (int(round(cu + gap)), top, fw, h)]

    def finger_mask(self, size, width_mm):
        mask = np.zeros((size[1], size[0]), np.uint8)
        for x, y, w, h in self.finger_rects(width_mm, size):
            mask[y:y + h, max(x, 0):max(x + w, 0)] = 255
        return mask

    def render(self, T_wc, K, size, flange=None, gripper_mm=0.0, noise=True):
        """BGR image seen by a camera at T_wc (base -> camera, mm) with intrinsics K.

        flange: (xyz_m, rpy_rad) of the arm, so a held object is drawn in the gripper.
        noise=False skips the image noise (and the shared random generator).
        """
        w, h = size
        big = np.full((h * SUPERSAMPLE, w * SUPERSAMPLE, 3), TABLE_GREY, np.float32)
        T_cw = np.linalg.inv(T_wc)
        # Output pixel i of the 2x downsample averages big pixels 2i, 2i+1: x_big = 2x + 0.5.
        up = np.array([[SUPERSAMPLE, 0, 0.5], [0, SUPERSAMPLE, 0.5], [0, 0, 1]])
        w_mm, h_mm = self.board_size_mm()
        outline = self.plane_to_world([[sx * (w_mm / 2 + BORDER_MM), sy * (h_mm / 2 + BORDER_MM)]
                                       for sx in (-1, 1) for sy in (-1, 1)])
        depths = (outline @ T_cw[:3, :3].T + T_cw[:3, 3])[:, 2]
        if self.board_present and np.all(depths > 1.0):
            rb = self.board_rot.as_matrix()
            plane_to_world = np.column_stack([rb[:, 0], rb[:, 1], self.board_center])
            Rcw, tcw = T_cw[:3, :3], T_cw[:3, 3]
            H_plane = K @ np.column_stack([Rcw @ plane_to_world[:, 0], Rcw @ plane_to_world[:, 1],
                                           Rcw @ plane_to_world[:, 2] + tcw])
            H = up @ H_plane @ self._tex_to_plane
            dsize = (w * SUPERSAMPLE, h * SUPERSAMPLE)
            board = cv2.warpPerspective(self._texture, H, dsize, flags=cv2.INTER_LINEAR)
            mask = cv2.warpPerspective(np.ones_like(self._texture), H, dsize, flags=cv2.INTER_LINEAR)
            big = big * (1 - mask[..., None]) + board[..., None] * mask[..., None]
        with self.lock:
            objects = self.object_poses(*flange) if flange is not None else list(self.objects)
            boxes = [(obj.vertices(), obj.color_rgb) for obj in objects]
        # Painted far to near, so a stacked object covers the one under it.
        boxes.sort(key=lambda box: -float((box[0] @ T_cw[:3, :3].T + T_cw[:3, 3])[:, 2].mean()))
        for verts, rgb in boxes:
            if np.any((verts @ T_cw[:3, :3].T + T_cw[:3, 3])[:, 2] <= 1.0):
                continue
            px = self.project(verts, T_wc, K) * SUPERSAMPLE + 0.5
            px = np.round(px * 4).astype(np.int32)  # 2 fractional bits
            bgr = rgb[::-1]
            cv2.fillConvexPoly(big, cv2.convexHull(px), tuple(SIDE_SHADE * v for v in bgr), lineType=cv2.LINE_8,
                               shift=2)
            cv2.fillConvexPoly(big, cv2.convexHull(px[4:]), bgr, lineType=cv2.LINE_8, shift=2)  # the top face
        img = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
        for x, y, fw, fh in self.finger_rects(gripper_mm, size):
            img[y:y + fh, max(x, 0):max(x + fw, 0)] = FINGER_GREY
        img = cv2.GaussianBlur(img, (0, 0), 0.6)
        if noise and self.noise > 0:
            img = img + self.rng.normal(0.0, self.noise, img.shape).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)


    # The side camera.

    def side_table_offset(self):
        """table frame = world - (table_offset, 0): the sim's table plane is z = 0."""
        return np.array([*self.table_offset, 0.0])

    def _make_side_textures(self):
        rng = np.random.default_rng(7)
        (x0, x1), (y0, y1) = SIDE_TABLE_MM
        cols, rows = int((x1 - x0) * SIDE_PX_PER_MM), int((y1 - y0) * SIDE_PX_PER_MM)
        grain = cv2.GaussianBlur(rng.normal(0.0, 1.0, (rows, cols)).astype(np.float32), (0, 0), sigmaX=40, sigmaY=2)
        grain = grain / (np.abs(grain).max() + 1e-6)
        table = TABLE_GREY + 9.0 * grain
        for x, y, w, h, level in ((40, 120, 260, 6, 150), (700, 300, 6, 220, 160), (250, 950, 180, 5, 155)):  # tape marks
            table[y:y + h, x:x + w] = level
        wall_cols, wall_rows = int(1500 * SIDE_PX_PER_MM), int((SIDE_WALL_Z_MM[1] - SIDE_WALL_Z_MM[0]) * SIDE_PX_PER_MM)
        wall = np.full((wall_rows, wall_cols), 170.0, np.float32)
        for x, y, w, h, level in ((150, 300, 220, 300, 120), (600, 250, 140, 380, 215), (950, 420, 300, 160, 135),
                                  (0, 700, 1500, 30, 110)):
            wall[y:y + h, x:x + w] = level
        return table, wall

    def _plane_into(self, big, texture, origin, ex, ey, T_wc, K, size):
        """Paint a textured plane (origin + ex u + ey v, u and v in texture px / SIDE_PX_PER_MM) where camera rays hit it
        in front of the camera."""
        w, h = size
        T_cw = np.linalg.inv(T_wc)
        Rcw, tcw = T_cw[:3, :3], T_cw[:3, 3]
        up = np.array([[SUPERSAMPLE, 0, 0.5], [0, SUPERSAMPLE, 0.5], [0, 0, 1]])
        s = 1.0 / SIDE_PX_PER_MM
        H = up @ K @ np.column_stack([Rcw @ ex * s, Rcw @ ey * s, Rcw @ origin + tcw])
        dsize = (w * SUPERSAMPLE, h * SUPERSAMPLE)
        painted = cv2.warpPerspective(texture, H, dsize, flags=cv2.INTER_LINEAR)
        cover = cv2.warpPerspective(np.ones_like(texture), H, dsize, flags=cv2.INTER_LINEAR)
        # A homography also maps rays that hit the plane behind the camera: keep the ones that hit it in front.
        xs, ys = np.meshgrid((np.arange(dsize[0]) + 0.5) / SUPERSAMPLE - 0.5, (np.arange(dsize[1]) + 0.5) / SUPERSAMPLE - 0.5)
        rays = np.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones_like(xs)], axis=-1) @ T_wc[:3, :3].T
        normal = np.cross(ex, ey)
        along = rays @ normal
        hit = (normal @ (origin - T_wc[:3, 3])) / np.where(np.abs(along) < 1e-9, 1e-9, along)
        cover = cover * (hit > 0)
        return big * (1 - cover[..., None]) + painted[..., None] * cover[..., None]

    def _side_static(self, T_wc, K, size):
        """Wall, table and board for a camera pose: they don't move, so this is cached."""
        key = (T_wc.round(6).tobytes(), K.round(6).tobytes(), tuple(size), self.board_present)
        if key not in self._side_background:
            if self._side_textures is None:
                self._side_textures = self._make_side_textures()
            table, wall = self._side_textures
            w, h = size
            big = np.full((h * SUPERSAMPLE, w * SUPERSAMPLE, 3), BACKGROUND_GREY, np.float32)
            big = self._plane_into(big, wall, np.array([-400.0, SIDE_WALL_Y_MM, SIDE_WALL_Z_MM[1]]), np.array([1.0, 0, 0]),
                                   np.array([0, 0, -1.0]), T_wc, K, size)
            (x0, _), (y0, _) = SIDE_TABLE_MM
            big = self._plane_into(big, table, np.array([x0, y0, 0.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                                   T_wc, K, size)
            if self.board_present:
                w_mm, h_mm = self.board_size_mm()
                rb = self.board_rot.as_matrix()
                corner = self.plane_to_world([[-(w_mm / 2 + BORDER_MM), -(h_mm / 2 + BORDER_MM)]])[0]
                scale = TEXTURE_PX_PER_MM / SIDE_PX_PER_MM
                big = self._plane_into(big, self._texture, corner, rb[:, 0] / scale, rb[:, 1] / scale, T_wc, K, size)
            self._side_background = {key: big}  # one pose at a time: the camera is fixed
        return self._side_background[key]

    def render_side(self, T_wc, K, size, flange=None, joints=None, gripper_mm=0.0, noise=True):
        """BGR image from a fixed camera at T_wc (base -> camera, mm): table, wall, board, objects and the arm."""
        from . import arm_shape

        w, h = size
        big = self._side_static(T_wc, K, size).copy()
        T_cw = np.linalg.inv(T_wc)
        with self.lock:
            objects = self.object_poses(*flange) if flange is not None else list(self.objects)
            boxes = [(obj.vertices(), obj.color_rgb) for obj in objects]
        items = []  # (depth, kind, data): painted far to near
        for verts, rgb in boxes:
            depth = (verts @ T_cw[:3, :3].T + T_cw[:3, 3])[:, 2]
            if np.all(depth > 1.0):
                items.append((float(depth.mean()), "box", (verts, rgb)))
        if joints is not None:
            caps = arm_shape.capsules(joints, gripper_mm, self._arm_tip, self.closing_axis)
            centres, radii = arm_shape.samples(caps)
            for c, r in zip(centres, radii):
                depth = float((T_cw[:3, :3] @ c + T_cw[:3, 3])[2])
                if depth > 1.0:
                    items.append((depth, "ball", (c, r, depth)))
        for _, kind, data in sorted(items, key=lambda item: -item[0]):
            if kind == "box":
                verts, rgb = data
                px = np.round((self.project(verts, T_wc, K) * SUPERSAMPLE + 0.5) * 4).astype(np.int32)
                bgr = rgb[::-1]
                cv2.fillConvexPoly(big, cv2.convexHull(px), tuple(SIDE_SHADE * v for v in bgr), lineType=cv2.LINE_8, shift=2)
                cv2.fillConvexPoly(big, cv2.convexHull(px[4:]), bgr, lineType=cv2.LINE_8, shift=2)
            else:
                c, r, depth = data
                uv = self.project(c[None], T_wc, K)[0] * SUPERSAMPLE + 0.5
                radius = r * K[0, 0] / depth * SUPERSAMPLE
                cv2.circle(big, (int(round(uv[0] * 4)), int(round(uv[1] * 4))), int(round(radius * 4)),
                           (ARM_GREY,) * 3, -1, lineType=cv2.LINE_8, shift=2)
        img = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
        img = cv2.GaussianBlur(img, (0, 0), 0.6)
        if noise and self.noise > 0:
            img = img + self._side_rng.normal(0.0, self.noise, img.shape).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)


def side_camera_truth(side):
    """{T_wc, K, size} of the sim tripod camera: at xyz_mm, aimed at look_at_mm with the world z up, plus an optional
    nudge {xyz_mm, rpy_deg} (a bumped tripod)."""
    position = np.asarray(side["xyz_mm"], dtype=float)
    forward = np.asarray(side["look_at_mm"], dtype=float) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([right, down, forward])
    T[:3, 3] = position
    nudge = side.get("nudge")
    if nudge:
        T[:3, :3] = T[:3, :3] @ R.from_euler("xyz", nudge.get("rpy_deg", [0, 0, 0]), degrees=True).as_matrix()
        T[:3, 3] += np.asarray(nudge.get("xyz_mm", [0, 0, 0]), dtype=float)
    w, h = side.get("size", [1280, 720])
    f = (w / 2.0) / math.tan(math.radians(side.get("fov_deg", 70.0)) / 2.0)
    K = np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]])
    return {"T_wc": T, "K": K, "size": (int(w), int(h))}


class GraspingSimArm(SimArm):
    """SimArm whose gripper commands go through the sim world's grasp physics."""

    def __init__(self, config, world, read_only=False):
        super().__init__(config, read_only)
        self.world = world

    def _set_gripper(self, width_m, force_n):
        st = self.state()
        target = width_m * 1000.0
        # The physics decide where the fingers stop; realtime mode then animates them there.
        actual = self.world.gripper_command(st.xyz_m, st.rpy_rad, self._gripper_width * 1000.0, target)
        self._gripper_force = force_n
        if not self._animate_width(actual / 1000.0):
            return f"error: sim gripper stopped by estop at {self._gripper_width * 1000:.1f} mm"
        if abs(actual - target) > 0.5:
            return (f"ok: sim fingers stopped at {actual:.1f} mm (target {target:.1f} mm), "
                    f"holding {self.world.held_name()}")
        return f"ok: sim gripper at {actual:.1f} mm, {force_n:g} N"



# blocksworld: sim_calibration() and write_sim_calibration() were removed here: they need the calibration modules
# (geometry, detect, side_calib, steps.side) that this repo does not copy.
