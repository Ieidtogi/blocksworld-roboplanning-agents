"""The two actions, pickup(X) and place(X, Y), with their preconditions and effects."""

from dataclasses import dataclass

from blocksworld.state import blocks, is_clear, make_state


@dataclass(frozen=True)
class Action:
    """pickup(block), or place(block, target) where target is "table" or a block."""
    name: str
    block: str
    target: str | None = None

    def __str__(self):
        if self.name == "pickup":
            return f"pickup({self.block})"
        return f"place({self.block}, {self.target})"


def check(state, action):
    """Return None if the action is legal in this state, otherwise a short reason."""
    x, y = action.block, action.target
    if action.name == "pickup":
        if state.holding is not None:
            return "hand is not empty"
        if x not in blocks(state):
            return f"{x} does not exist"
        if not is_clear(state, x):
            return f"{x} is not clear"
        return None
    if action.name == "place":
        if state.holding != x:
            return f"not holding {x}"
        if y == x:
            return f"cannot place {x} on itself"
        if y != "table" and y not in blocks(state):
            return f"{y} does not exist"
        if y != "table" and not is_clear(state, y):
            return f"{y} is not clear"
        return None
    return f"unknown action {action.name}"


def apply(state, action):
    """Return the state after a legal action. Call check() first."""
    on = dict(state.on)
    if action.name == "pickup":
        del on[action.block]
        return make_state(on, holding=action.block)
    on[action.block] = action.target
    return make_state(on, holding=None)


def applicable(state):
    """All legal actions in this state."""
    if state.holding is None:
        candidates = [Action("pickup", b) for b in blocks(state)]
    else:
        targets = ["table"] + blocks(state)
        candidates = [Action("place", state.holding, y) for y in targets]
    # Filtering with check() keeps this list consistent with the preconditions.
    return [a for a in candidates if check(state, a) is None]
