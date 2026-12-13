"""Read the blocks back from the sim world as a symbolic Blocks World state."""

import math

from blocksworld.state import make_state

RESTING_MM = 1.0  # a block whose bottom is this close to another's top rests on it
TOUCH_MM = 15.0   # ...if their centers are also less than half a block apart sideways


def state_from_world(world):
    """(state, largest xy offset in mm between a block and the block it rests on).

    A block on the table rests on "table"; otherwise on the block whose top meets its bottom and whose footprint is
    under it. A block that is still held, or floats with nothing under it, raises ValueError.
    """
    if world.held is not None:
        raise ValueError(f"block {world.held_name()} is still in the gripper")
    on, worst = {}, 0.0
    for block in world.objects:
        if abs(block.z - world.table_z) <= RESTING_MM:
            on[block.name] = "table"
            continue
        for other in world.objects:
            offset = math.dist(block.center, other.center)
            if other is not block and abs(other.z + other.dims[2] - block.z) <= RESTING_MM and offset < TOUCH_MM:
                on[block.name] = other.name
                worst = max(worst, offset)
                break
        else:
            raise ValueError(f"block {block.name} rests on nothing (z {block.z - world.table_z:.1f} mm)")
    return make_state(on), worst
