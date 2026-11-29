from blocksworld.prompts import build_prompt
from blocksworld.state import from_towers, to_text

INITIAL = from_towers([["A", "C"], ["B"]])
GOAL = from_towers([["C", "B", "A"]])


def test_prompt_contents():
    prompt = build_prompt(INITIAL, GOAL)
    assert "Blocks: A, B, C." in prompt
    assert f"Initial state: {to_text(INITIAL)}" in prompt
    assert f"Goal state: {to_text(GOAL)}" in prompt
    assert "pickup(X)" in prompt and "place(X, Y)" in prompt
    assert '"PLAN"' in prompt and '"END"' in prompt
    assert "as few actions as possible" in prompt


def test_prompt_gives_no_solution_hints():
    prompt = build_prompt(INITIAL, GOAL).lower()
    for word in ["a*", "heuristic", "search", "optimal length"]:
        assert word not in prompt


def test_prompt_is_deterministic():
    assert build_prompt(INITIAL, GOAL) == build_prompt(INITIAL, GOAL)
