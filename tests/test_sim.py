"""Sim tests. They need the apt numpy/scipy/opencv/yaml, so run them with the system python3:
    python3 -m pytest tests/test_sim.py
In the repo's .venv (which has none of those) they are skipped."""

import pytest

for module in ("scipy", "cv2", "yaml"):
    pytest.importorskip(module)

from blocksworld.actions import Action  # noqa: E402
from blocksworld.state import from_towers, to_dict  # noqa: E402
from sim.executor import execute_plan  # noqa: E402
from sim.readback import state_from_world  # noqa: E402
from sim.scene import SLOTS, make_sim, scene_from_state  # noqa: E402

SUSSMAN_START = from_towers([["A", "C"], ["B"]])
SUSSMAN_GOAL = from_towers([["C", "B", "A"]])
SUSSMAN_PLAN = [Action("pickup", "C"), Action("place", "C", "table"), Action("pickup", "B"),
                Action("place", "B", "C"), Action("pickup", "A"), Action("place", "A", "B")]


def test_scene_puts_each_tower_on_its_own_slot():
    objects = {o["name"]: o for o in scene_from_state(SUSSMAN_START)["sim"]["objects"]}
    assert objects["A"]["xy_mm"] == objects["C"]["xy_mm"] == list(SLOTS[0])
    assert objects["B"]["xy_mm"] == list(SLOTS[1])
    assert (objects["A"]["z_mm"], objects["C"]["z_mm"], objects["B"]["z_mm"]) == (0, 30, 0)


def test_readback_of_a_fresh_scene_gives_the_same_state():
    _, world, _ = make_sim(scene_from_state(SUSSMAN_GOAL))
    state, offset = state_from_world(world)
    assert state == SUSSMAN_GOAL and offset == 0


def test_sussman_plan_reaches_the_goal():
    problem = {"initial": to_dict(SUSSMAN_START), "goal": to_dict(SUSSMAN_GOAL)}
    record = execute_plan(problem, SUSSMAN_PLAN)
    assert record["executed_ok"] and record["reached_goal"], record
