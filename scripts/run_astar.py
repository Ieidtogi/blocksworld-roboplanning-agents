"""Run A* (h_strong, then h_plain) on every benchmark problem and save a results CSV.

Run from the repo root, e.g.:
    python -m scripts.run_astar --sizes 3 4 5 6 --out results/astar_n3-6.csv
"""

import argparse
import csv
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

from blocksworld.astar import astar, h_plain, h_strong
from blocksworld.state import from_dict
from blocksworld.validator import validate

COLUMNS = ["problem_id", "n_blocks", "agent", "model_id", "valid", "failure_type",
           "failing_step", "plan_length", "optimal_length", "opt_ratio", "time_s",
           "nodes_expanded", "truncated", "raw_output_path", "heuristic", "status"]
HEURISTICS = [("astar_strong", "h_strong", h_strong), ("astar_plain", "h_plain", h_plain)]


def make_row(problem, agent, heuristic_name, search, check, optimal_length):
    """One CSV row. `check` is the validator result, or None if no plan was found."""
    plan_length = len(search.plan) if search.plan is not None else None
    ratio = plan_length / optimal_length if plan_length and optimal_length else None
    return {
        "problem_id": problem["id"], "n_blocks": problem["n"], "agent": agent,
        "model_id": "", "truncated": "", "raw_output_path": "",
        "valid": check.valid if check else False,
        "failure_type": check.failure_type if check else search.status,
        "failing_step": check.failing_step if check else None,
        "plan_length": plan_length, "optimal_length": optimal_length, "opt_ratio": ratio,
        "time_s": round(search.runtime_s, 4), "nodes_expanded": search.nodes_expanded,
        "heuristic": heuristic_name, "status": search.status,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-limit", type=float, default=600, help="seconds per search")
    parser.add_argument("--max-nodes", type=int, default=5_000_000)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(range(3, 11)))
    parser.add_argument("--out", type=Path, default=Path("results/astar.csv"))
    args = parser.parse_args()

    info_path = args.out.with_name(args.out.stem + "_run_info.json")  # astar.csv -> astar_run_info.json
    for path in [args.out, info_path]:
        if path.exists():
            sys.exit(f"{path} already exists; results are never overwritten.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Record the settings next to the CSV, since the CSV itself doesn't contain them.
    info = {"max_nodes": args.max_nodes, "time_limit_s": args.time_limit, "sizes": args.sizes,
            "date": datetime.now().isoformat(timespec="seconds"),
            "python_version": platform.python_version()}
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    with open("data/benchmark.jsonl") as f:
        problems = [json.loads(line) for line in f]
    problems = [p for p in problems if p["n"] in args.sizes]

    with open(args.out, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS)
        writer.writeheader()
        for problem in problems:
            initial, goal = from_dict(problem["initial"]), from_dict(problem["goal"])
            optimal_length = None  # set by h_strong, which runs first
            for agent, name, heuristic in HEURISTICS:
                search = astar(initial, goal, heuristic, args.time_limit, args.max_nodes)
                check = validate(initial, goal, search.plan) if search.plan is not None else None
                if name == "h_strong" and search.status == "solved":
                    optimal_length = len(search.plan)
                writer.writerow(make_row(problem, agent, name, search, check, optimal_length))
                out.flush()  # keep finished rows if the run is interrupted
                length = len(search.plan) if search.plan is not None else "-"
                print(f"{problem['id']}  {name:8}  {search.status:10}  len={length}  "
                      f"nodes={search.nodes_expanded}  {search.runtime_s:.2f}s", flush=True)


if __name__ == "__main__":
    main()
