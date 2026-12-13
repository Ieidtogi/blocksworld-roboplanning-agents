"""Turn a Blocks World state into a sim scene, and build the simulated world and arm for it."""

from pathlib import Path

import yaml

from blocksworld.state import towers
from sim.piper.config import load_config
from sim.piper.sim_world import GraspingSimArm, SimWorld

CONFIG = Path(__file__).parent / "config" / "sim.yaml"
BLOCK_MM = 30.0
# 10 fixed table slots (x, y in mm, base frame): 2 rows x 5. All are inside the arm's straight-down reach from the
# table up to the travel height (sim/executor.py check_reach). 80-90 mm apart: room for a 30 mm cube between
# fingers opened to 50 mm.
SLOTS = [(x, y) for x in (220.0, 310.0) for y in (-160.0, -80.0, 0.0, 80.0, 160.0)]
COLORS = [(200, 30, 30), (30, 60, 200), (30, 150, 60), (230, 180, 20), (140, 60, 180),
          (240, 120, 20), (20, 170, 170), (220, 90, 150), (120, 80, 40), (90, 90, 90)]


def scene_from_state(state, path=None):
    """Sim objects for a state: tower i on slot i, block k of a tower (from the bottom) at z_mm = k x 30.

    Writes the scene as YAML to path (if given) and returns it ({"sim": {"objects": [...]}}).
    """
    if len(towers(state)) > len(SLOTS):
        raise ValueError(f"{len(towers(state))} towers but only {len(SLOTS)} table slots")
    objects = []
    for slot, tower in zip(SLOTS, towers(state)):
        for level, block in enumerate(tower):
            color = COLORS[(ord(block) - ord("A")) % len(COLORS)]
            objects.append({"name": block, "dims_mm": [BLOCK_MM] * 3, "xy_mm": list(slot),
                            "z_mm": level * BLOCK_MM, "yaw_deg": 0.0, "color_rgb": list(color)})
    scene = {"sim": {"objects": objects}}
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(scene, sort_keys=False, default_flow_style=None))
    return scene


def make_sim(scene, realtime=True):
    """(cfg, world, arm) for a scene: the sim config with the scene's objects, its SimWorld, and a grasping SimArm.

    realtime=True makes every move step along its path (as the sim's RViz view does); the executor counts the steps
    through the arm's pace hook instead of sleeping, which gives the simulated execution time.
    """
    cfg = load_config(CONFIG)
    cfg["sim"]["objects"] = scene["sim"]["objects"]
    cfg["sim"]["realtime"] = realtime
    world = SimWorld(cfg)
    return cfg, world, GraspingSimArm(cfg, world)
