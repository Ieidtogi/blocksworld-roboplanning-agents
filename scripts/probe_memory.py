"""Measure the peak memory of one A* search, to choose run_astar's --max-nodes.

Run from the repo root, e.g.:
    python -m scripts.probe_memory n10_p01 h_plain 500000
Run each probe in its own process: peak memory is measured for the whole process.
"""

import json
import resource
import sys

from blocksworld.astar import astar, h_plain, h_strong
from blocksworld.state import from_dict

HEURISTICS = {"h_plain": h_plain, "h_strong": h_strong}
TIME_LIMIT_S = 3600  # high, so only the node limit stops the search


def peak_mb():
    """Peak memory of this process so far, in MB (Linux reports ru_maxrss in KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    problem_id, heuristic_name, max_nodes = sys.argv[1], sys.argv[2], int(sys.argv[3])
    with open("data/benchmark.jsonl") as f:
        problem = next(p for p in map(json.loads, f) if p["id"] == problem_id)

    before = peak_mb()
    result = astar(from_dict(problem["initial"]), from_dict(problem["goal"]),
                   HEURISTICS[heuristic_name], TIME_LIMIT_S, max_nodes)
    after = peak_mb()

    length = len(result.plan) if result.plan is not None else "-"
    per_node_kb = (after - before) * 1024 / max(result.nodes_expanded, 1)
    print(f"{problem_id} {heuristic_name} {result.status} len={length} "
          f"nodes={result.nodes_expanded:,} {result.runtime_s:.1f}s "
          f"baseline={before:.0f}MB peak={after:.0f}MB per_node={per_node_kb:.2f}KB")


if __name__ == "__main__":
    main()
