"""Check a plan by simulating it from the initial state."""

from dataclasses import dataclass

from blocksworld.actions import apply, check


@dataclass(frozen=True)
class Result:
    """Outcome of validating one plan.

    failure_type: None if valid, else "illegal_action" or "wrong_final_state".
    failing_step: 1-based index of the illegal action, else None.
    """
    valid: bool
    failure_type: str | None
    failing_step: int | None
    reason: str | None
    plan_length: int


def validate(initial, goal, actions):
    """Apply the actions in order and report whether they reach the goal."""
    n = len(actions)
    if n == 0:
        return Result(False, "wrong_final_state", None, "empty plan", 0)

    state = initial
    for step, action in enumerate(actions, start=1):
        reason = check(state, action)
        if reason is not None:
            return Result(False, "illegal_action", step, f"{action}: {reason}", n)
        state = apply(state, action)

    if state.holding is not None:
        return Result(False, "wrong_final_state", None, f"ends holding {state.holding}", n)
    if state != goal:
        return Result(False, "wrong_final_state", None, "final state does not match the goal", n)
    return Result(True, None, None, None, n)
