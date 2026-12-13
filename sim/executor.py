"""Execute a Blocks World plan on the simulated PiPER. Deterministic, no LLM: each action becomes fixed arm moves.

  pickup(X)    open the gripper, cross above X at the travel height, go down to X's middle, close, rise.
  place(X, Y)  cross above Y's top (or the first free table slot), go down until X is 1 mm above it, open, rise.

Every move is the copied arm layer's move_pose_in_steps, so its IK and safety checks apply; the first move that
fails stops the plan as a motion failure. Heights below are the fingertip's, in mm above the table.
"""

import math
import time

from blocksworld.state import from_dict
from sim.piper import safety
from sim.piper.arm import is_ok, move_pose_in_steps
from sim.piper.sim_arm import STEP_S
from sim.readback import state_from_world
from sim.scene import BLOCK_MM, SLOTS, make_sim, scene_from_state

TRAVEL_MM = 345.0  # above a 10-block tower (300 mm), with the held block's bottom 15 mm clear of it
OPEN_MM = 50.0     # gripper opening before a grasp and after a release
RELEASE_GAP_MM = 1.0
DOWN = [math.pi, 0.0, math.pi]  # gripper pointing straight down (PiPER rpy 180, 0, 180)


class MotionFailure(Exception):
    """An arm move or a grasp/release did not do what the action needs."""


class Executor:
    def __init__(self, cfg, world, arm):
        self.world, self.arm = world, arm
        self.tip_mm = cfg["sim"]["fingertip_mm"][2]  # flange -> fingertip along the tool axis
        self.steps = 0
        arm.pace = self._count  # realtime moves call this after each STEP_S step instead of sleeping

    def _count(self):
        self.steps += 1

    def _move(self, x, y, height):
        """Fingertip to (x, y) at height above the table, in a straight line."""
        z = self.world.table_z + height + self.tip_mm
        result = move_pose_in_steps(self.arm, [x / 1000, y / 1000, z / 1000], DOWN)
        if not is_ok(result):
            raise MotionFailure(result)

    def _gripper(self, width_mm):
        result = self.arm.set_gripper(width_mm / 1000)
        if not is_ok(result):
            raise MotionFailure(result)

    def _block(self, name):
        return next(b for b in self.world.objects if b.name == name)

    def _down_at(self, x, y, height):
        """Cross above (x, y) at the travel height, then go straight down to height."""
        self._move(x, y, TRAVEL_MM)
        self._move(x, y, height)

    def _rise(self):
        x, y, _ = (v * 1000 for v in self.arm.state().xyz_m)
        self._move(x, y, TRAVEL_MM)

    def free_slot(self):
        """The first table slot with no block on it (the held block doesn't count)."""
        others = [b for b in self.world.objects if b.name != self.world.held_name()]
        for x, y in SLOTS:
            if all(math.hypot(b.center[0] - x, b.center[1] - y) >= BLOCK_MM for b in others):
                return x, y
        raise MotionFailure("no free table slot")

    def pickup(self, name):
        block = self._block(name)
        self._gripper(OPEN_MM)
        self._down_at(block.center[0], block.center[1], block.z - self.world.table_z + BLOCK_MM / 2)
        self._gripper(0.0)
        if self.world.held_name() != name:
            raise MotionFailure(f"grasp missed {name} (holding {self.world.held_name()})")
        self._rise()

    def place(self, name, target):
        if target == "table":
            (x, y), top = self.free_slot(), 0.0
        else:
            support = self._block(target)
            (x, y), top = support.center, support.z - self.world.table_z + BLOCK_MM
        self._down_at(x, y, top + BLOCK_MM / 2 + RELEASE_GAP_MM)
        self._gripper(OPEN_MM)
        if self.world.held is not None:
            raise MotionFailure(f"release failed: still holding {self.world.held_name()}")
        self._rise()

    def run(self, action):
        if action.name == "pickup":
            self.pickup(action.block)
        else:
            self.place(action.block, action.target)


def execute_plan(problem, actions, sim=None, scene_path=None):
    """Run actions from the problem's initial state, read the blocks back and compare with the goal.

    sim: an already built (cfg, world, arm), e.g. one shown in RViz; by default a new one from the initial state
    (its scene is also written to scene_path, if given). Returns a dict with executed_ok, reached_goal,
    failing_step, motion_failure, sim_time_s (simulated arm time), wall_time_s and max_xy_error_mm.
    """
    initial, goal = from_dict(problem["initial"]), from_dict(problem["goal"])
    cfg, world, arm = sim or make_sim(scene_from_state(initial, scene_path))
    executor = Executor(cfg, world, arm)
    record = {"executed_ok": True, "failing_step": "", "motion_failure": ""}
    start = time.perf_counter()
    for step, action in enumerate(actions, start=1):
        try:
            executor.run(action)
        except MotionFailure as e:
            record.update(executed_ok=False, failing_step=step, motion_failure=f"{action}: {e}")
            break
    try:
        state, offset = state_from_world(world)
        record.update(reached_goal=state == goal, max_xy_error_mm=round(offset, 2))
    except ValueError as e:
        record.update(reached_goal=False, max_xy_error_mm="")
        record["motion_failure"] = (record["motion_failure"] + "; " if record["motion_failure"] else "") + str(e)
    record.update(sim_time_s=round(executor.steps * STEP_S, 1),
                  wall_time_s=round(time.perf_counter() - start, 1))
    return record


def check_reach(cfg, step_mm=30.0):
    """Slots where the arm can't point straight down at every height from a bottom-block grasp to the travel
    height, each as (x, y, height). An empty list means every slot is reachable."""
    room = safety.joint_margin(cfg["safety"]) + 0.5  # as arm.py plans: a little more than the safety margin
    table_z, tip = cfg["sim"]["table_z_mm"], cfg["sim"]["fingertip_mm"][2]
    heights = [BLOCK_MM / 2 + k * step_mm for k in range(int((TRAVEL_MM - BLOCK_MM / 2) // step_mm) + 1)]
    heights.append(TRAVEL_MM)
    failures = []
    for x, y in SLOTS:
        for h in heights:
            xyz = [x / 1000, y / 1000, (table_z + h + tip) / 1000]
            if safety.solve_with_room(xyz, DOWN, None, room) is None:
                failures.append((x, y, h))
    return failures
