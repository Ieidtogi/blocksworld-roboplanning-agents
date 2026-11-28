from blocksworld.actions import Action, applicable, apply, check
from blocksworld.state import from_towers, make_state

# C on A, A and B on the table, hand empty.
SUSSMAN = from_towers([["A", "C"], ["B"]])
# Same blocks, but C is in the hand.
HOLDING_C = make_state({"A": "table", "B": "table"}, holding="C")


def test_text_form():
    assert str(Action("pickup", "A")) == "pickup(A)"
    assert str(Action("place", "A", "table")) == "place(A, table)"
    assert str(Action("place", "A", "B")) == "place(A, B)"


def test_pickup_preconditions():
    assert check(SUSSMAN, Action("pickup", "C")) is None
    assert check(HOLDING_C, Action("pickup", "A")) == "hand is not empty"
    assert check(SUSSMAN, Action("pickup", "Z")) == "Z does not exist"
    assert check(SUSSMAN, Action("pickup", "A")) == "A is not clear"


def test_place_preconditions():
    assert check(HOLDING_C, Action("place", "C", "table")) is None
    assert check(HOLDING_C, Action("place", "C", "B")) is None
    assert check(SUSSMAN, Action("place", "C", "table")) == "not holding C"
    assert check(HOLDING_C, Action("place", "A", "table")) == "not holding A"
    assert check(HOLDING_C, Action("place", "C", "C")) == "cannot place C on itself"
    assert check(HOLDING_C, Action("place", "C", "Z")) == "Z does not exist"
    on_a = make_state({"A": "table", "B": "A"}, holding="C")
    assert check(on_a, Action("place", "C", "A")) == "A is not clear"


def test_unknown_action():
    assert check(SUSSMAN, Action("stack", "C", "B")) == "unknown action stack"


def test_apply():
    after_pickup = apply(SUSSMAN, Action("pickup", "C"))
    assert after_pickup == HOLDING_C
    after_place = apply(after_pickup, Action("place", "C", "B"))
    assert after_place == from_towers([["A"], ["B", "C"]])


def test_applicable():
    assert set(applicable(SUSSMAN)) == {Action("pickup", "B"), Action("pickup", "C")}
    assert set(applicable(HOLDING_C)) == {
        Action("place", "C", "table"),
        Action("place", "C", "A"),
        Action("place", "C", "B"),
    }
