import random
from collections import deque

from blocksworld.actions import applicable, apply
from blocksworld.astar import astar, h_plain, h_strong
from blocksworld.generator import random_problem
from blocksworld.state import from_towers
from blocksworld.validator import validate

TIME_LIMIT = 60
MAX_NODES = 1_000_000


def solve(initial, goal, heuristic):
    """Run A*, check that it solved the problem with a valid plan, and return the plan length."""
    result = astar(initial, goal, heuristic, TIME_LIMIT, MAX_NODES)
    assert result.status == "solved"
    assert validate(initial, goal, result.plan).valid
    return len(result.plan)


def bfs_length(initial, goal):
    """Shortest plan length by breadth-first search (no heuristic)."""
    depth = {initial: 0}
    queue = deque([initial])
    while queue:
        state = queue.popleft()
        if state == goal:
            return depth[state]
        for action in applicable(state):
            child = apply(state, action)
            if child not in depth:
                depth[child] = depth[state] + 1
                queue.append(child)


def test_sussman_anomaly():
    initial = from_towers([["A", "C"], ["B"]])
    goal = from_towers([["C", "B", "A"]])
    assert solve(initial, goal, h_strong) == 6
    assert solve(initial, goal, h_plain) == 6


def test_both_heuristics_agree_on_random_problems():
    rng = random.Random(0)
    for n in [3, 4, 5]:
        for _ in range(10):
            initial, goal = random_problem(n, rng)
            assert solve(initial, goal, h_strong) == solve(initial, goal, h_plain)


def test_lengths_match_breadth_first_search():
    rng = random.Random(1)
    for n in [3, 4]:
        for _ in range(10):
            initial, goal = random_problem(n, rng)
            shortest = bfs_length(initial, goal)
            assert solve(initial, goal, h_strong) == shortest
            assert solve(initial, goal, h_plain) == shortest


def test_limits_stop_the_search():
    initial = from_towers([["A", "C"], ["B"]])
    goal = from_towers([["C", "B", "A"]])
    by_nodes = astar(initial, goal, h_strong, time_limit_s=60, max_nodes=1)
    assert by_nodes.status == "node_limit" and by_nodes.plan is None
    by_time = astar(initial, goal, h_strong, time_limit_s=0, max_nodes=MAX_NODES)
    assert by_time.status == "timeout" and by_time.plan is None
