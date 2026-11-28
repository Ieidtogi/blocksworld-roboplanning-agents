from blocksworld.actions import Action
from blocksworld.state import from_towers
from blocksworld.validator import validate

# Sussman anomaly: C on A, A and B on the table. Goal: A on B on C.
INITIAL = from_towers([["A", "C"], ["B"]])
GOAL = from_towers([["C", "B", "A"]])


def plan(*steps):
    """plan(("pickup", "C"), ("place", "C", "table"), ...) -> list of Actions."""
    return [Action(*step) for step in steps]


SUSSMAN_PLAN = plan(
    ("pickup", "C"), ("place", "C", "table"),
    ("pickup", "B"), ("place", "B", "C"),
    ("pickup", "A"), ("place", "A", "B"),
)


def test_sussman_plan_is_valid():
    result = validate(INITIAL, GOAL, SUSSMAN_PLAN)
    assert result.valid
    assert result.failure_type is None
    assert result.failing_step is None
    assert result.plan_length == 6


def test_illegal_action_reports_first_failing_step():
    # Steps 1-3 are legal (A is clear once C is on the table); step 4 picks up with a full hand.
    bad = plan(("pickup", "C"), ("place", "C", "table"), ("pickup", "A"), ("pickup", "B"))
    result = validate(INITIAL, GOAL, bad)
    assert not result.valid
    assert result.failure_type == "illegal_action"
    assert result.failing_step == 4
    assert result.reason == "pickup(B): hand is not empty"
    assert result.plan_length == 4


def test_illegal_first_action():
    result = validate(INITIAL, GOAL, plan(("pickup", "A")))
    assert result.failure_type == "illegal_action"
    assert result.failing_step == 1
    assert result.reason == "pickup(A): A is not clear"


def test_ending_while_holding_is_wrong_final_state():
    result = validate(INITIAL, GOAL, SUSSMAN_PLAN[:5])
    assert result.failure_type == "wrong_final_state"
    assert result.failing_step is None
    assert result.reason == "ends holding A"


def test_wrong_arrangement_is_wrong_final_state():
    result = validate(INITIAL, GOAL, SUSSMAN_PLAN[:4])
    assert not result.valid
    assert result.failure_type == "wrong_final_state"
    assert result.reason == "final state does not match the goal"
    assert result.plan_length == 4


def test_empty_plan_is_wrong_final_state():
    result = validate(INITIAL, GOAL, [])
    assert result.failure_type == "wrong_final_state"
    assert result.reason == "empty plan"
    assert result.plan_length == 0
