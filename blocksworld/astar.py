"""A* search over Blocks World states, with two admissible heuristics."""

import heapq
import time
from dataclasses import dataclass

from blocksworld.actions import applicable, apply


def misplaced(state, goal):
    """Number of blocks whose support differs from the goal. A held block counts."""
    on = dict(state.on)
    # A held block is missing from `on`, so on.get() gives None, which never matches.
    return sum(1 for block, support in goal.on if on.get(block) != support)


def h_plain(state, goal):
    """Misplaced blocks.

    Admissible: every misplaced block has to be moved at least once, and each
    action moves only one block, so at least this many actions remain.
    """
    return misplaced(state, goal)


def h_strong(state, goal):
    """2 x misplaced resting blocks, + 1 if a block is held.

    Admissible: a misplaced block that is resting needs its own pickup and place
    (2 actions), a held block needs at least a place (1 action), and no action
    serves two blocks, so at least this many actions remain.
    """
    held = 0 if state.holding is None else 1
    return 2 * (misplaced(state, goal) - held) + held


# Both heuristics are also consistent: one action changes the support of one block,
# so h changes by at most 1 per step. That is what lets A* with an explored set
# (never reopening a state) still return optimal plans.


@dataclass(frozen=True)
class SearchResult:
    """plan is a list of Actions, or None if the search stopped without one."""
    plan: list | None
    status: str  # "solved", "timeout", "node_limit", or "no_solution"
    nodes_expanded: int
    runtime_s: float


def astar(initial, goal, heuristic, time_limit_s, max_nodes):
    """A* graph search with unit action costs."""
    start = time.perf_counter()
    counter = 0  # final tie-break, so the heap never has to compare two States
    # Heap entries are (f, -g, counter, state): lowest f first, then highest g.
    frontier = [(heuristic(initial, goal), 0, counter, initial)]
    best_g = {initial: 0}
    parent = {}  # child state -> (parent state, action that led to it)
    explored = set()
    nodes_expanded = 0

    while frontier:
        _, neg_g, _, state = heapq.heappop(frontier)
        if state in explored:
            continue  # an older, worse copy of a state already expanded
        if state == goal:
            plan = rebuild_plan(parent, state)
            return SearchResult(plan, "solved", nodes_expanded, time.perf_counter() - start)
        if time.perf_counter() - start > time_limit_s:
            return SearchResult(None, "timeout", nodes_expanded, time.perf_counter() - start)
        if nodes_expanded >= max_nodes:
            return SearchResult(None, "node_limit", nodes_expanded, time.perf_counter() - start)

        explored.add(state)
        nodes_expanded += 1
        g = -neg_g + 1  # cost of every child: one more action
        for action in applicable(state):
            child = apply(state, action)
            if child not in explored and g < best_g.get(child, float("inf")):
                best_g[child] = g
                parent[child] = (state, action)
                counter += 1
                heapq.heappush(frontier, (g + heuristic(child, goal), -g, counter, child))

    # Cannot happen in Blocks World (every state can reach every other one).
    return SearchResult(None, "no_solution", nodes_expanded, time.perf_counter() - start)


def rebuild_plan(parent, state):
    """Follow parent links back from the goal to list the actions in order."""
    plan = []
    while state in parent:
        state, action = parent[state]
        plan.append(action)
    plan.reverse()
    return plan
