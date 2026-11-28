import json

from blocksworld.state import (from_dict, from_towers, is_clear, make_state, to_dict,
                               to_text, towers)

# Sussman anomaly initial state: C on A, A and B on the table.
SUSSMAN = from_towers([["A", "C"], ["B"]])


def test_towers_round_trip():
    assert towers(SUSSMAN) == [["A", "C"], ["B"]]
    assert from_towers(towers(SUSSMAN)) == SUSSMAN


def test_equal_arrangements_are_equal_states():
    assert from_towers([["B"], ["A", "C"]]) == SUSSMAN
    assert hash(from_towers([["B"], ["A", "C"]])) == hash(SUSSMAN)


def test_to_text():
    assert to_text(SUSSMAN) == "C is on A. A is on the table. B is on the table. The hand is empty."
    holding_c = make_state({"A": "table", "B": "table"}, holding="C")
    assert to_text(holding_c) == "A is on the table. B is on the table. The hand is holding C."


def test_dict_round_trip_through_json():
    holding_c = make_state({"A": "table", "B": "A"}, holding="C")
    for state in [SUSSMAN, holding_c]:
        assert from_dict(json.loads(json.dumps(to_dict(state)))) == state


def test_is_clear():
    assert is_clear(SUSSMAN, "C")
    assert is_clear(SUSSMAN, "B")
    assert not is_clear(SUSSMAN, "A")
    holding_c = make_state({"A": "table", "B": "table"}, holding="C")
    assert not is_clear(holding_c, "C")
