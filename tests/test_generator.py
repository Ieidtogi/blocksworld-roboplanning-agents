import random
from collections import Counter

from blocksworld.actions import applicable, apply
from blocksworld.generator import lah, random_problem, random_state
from blocksworld.state import from_towers


def all_states(n):
    """Every hand-empty arrangement of n blocks, found by exploring all legal moves."""
    start = from_towers([[name] for name in "ABCDEFGHIJ"[:n]])
    seen = {start}
    frontier = [start]
    while frontier:
        state = frontier.pop()
        for action in applicable(state):
            nxt = apply(state, action)
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    return {s for s in seen if s.holding is None}


def test_number_of_states():
    assert len(all_states(3)) == 13
    assert len(all_states(4)) == 73
    assert sum(lah(3, k) for k in range(1, 4)) == 13
    assert sum(lah(4, k) for k in range(1, 5)) == 73


def test_same_seed_same_problems():
    rng1, rng2 = random.Random(7), random.Random(7)
    first = [random_problem(6, rng1) for _ in range(20)]
    second = [random_problem(6, rng2) for _ in range(20)]
    assert first == second


def test_initial_differs_from_goal():
    rng = random.Random(0)
    for n in range(3, 11):
        for _ in range(25):
            initial, goal = random_problem(n, rng)
            assert initial != goal
            assert initial.holding is None and goal.holding is None


def test_states_are_uniform():
    rng = random.Random(1)
    counts = Counter(random_state(3, rng) for _ in range(13000))
    assert set(counts) == all_states(3)
    # Expected 1,000 each; standard deviation is about 30, so 850-1150 is a wide margin.
    for state, count in counts.items():
        assert 850 <= count <= 1150, (state, count)
