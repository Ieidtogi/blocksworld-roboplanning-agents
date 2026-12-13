"""Execute a sample of valid plans on the simulated PiPER and log one CSV row per run.

Run from the repo root with the system python3 (it has the apt numpy, scipy, opencv and yaml the sim needs):
    python3 -m scripts.run_sim                  # the sample -> results/sim_execution.csv
    python3 -m scripts.run_sim --check          # one 3-block plan, printed (a quick test, also in Docker)
    python3 -m scripts.run_sim --demo n10_p00   # RViz start/end screenshots (open RViz first: sim/scripts/sim_viz.sh)

Sample: for sizes 3, 6 and 10, the first two benchmark problems whose plans are valid in every condition, so all
conditions run the same problems. A* plans are recomputed (the A* CSV doesn't store them); LLM plans are parsed
from the saved raw responses.
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from blocksworld.astar import astar, h_strong
from blocksworld.parser import parse_plan
from blocksworld.state import from_dict
from sim.executor import check_reach, execute_plan
from sim.scene import make_sim, scene_from_state

LLM_CONDITIONS = ["claude_effort_high", "claude_effort_low", "qwen_think_off"]
CONDITIONS = ["astar_strong"] + LLM_CONDITIONS
SIZES, PER_SIZE = [3, 6, 10], 2
OUT = Path("results/sim_execution.csv")
COLUMNS = ["problem_id", "n_blocks", "condition", "plan_length", "executed_ok", "reached_goal", "failing_step",
           "motion_failure", "sim_time_s", "wall_time_s", "max_xy_error_mm"]


def load_problems():
    with open("data/benchmark.jsonl") as f:
        return {p["id"]: p for p in map(json.loads, f)}


def llm_rows():
    """condition -> {problem_id: CSV row}."""
    rows = {}
    for condition in LLM_CONDITIONS:
        with open(f"results/{condition}.csv") as f:
            rows[condition] = {r["problem_id"]: r for r in csv.DictReader(f)}
    return rows


def sample(problems, rows):
    """The first PER_SIZE problem ids of each size whose plans are valid in every LLM condition."""
    chosen = []
    for n in SIZES:
        ids = sorted(pid for pid, p in problems.items() if p["n"] == n
                     and all(rows[c][pid]["valid"] == "True" for c in LLM_CONDITIONS))
        chosen += ids[:PER_SIZE]
    return chosen


def plan_for(problem, condition, rows):
    """The condition's plan for a problem, as a list of Actions."""
    if condition == "astar_strong":
        # Same limits as results/astar.csv; h_strong solved every problem well inside them.
        result = astar(from_dict(problem["initial"]), from_dict(problem["goal"]), h_strong,
                       time_limit_s=600, max_nodes=1_500_000)
        return result.plan
    raw = json.loads(Path(rows[condition][problem["id"]]["raw_output_path"]).read_text())
    actions, error = parse_plan(raw["response"]["answer"])
    if error:
        raise ValueError(f"{condition} {problem['id']}: {error}")  # can't happen for a row marked valid
    return actions


def run_sample(problems, rows):
    if OUT.exists():
        sys.exit(f"{OUT} exists; results are never overwritten. Move it away first.")
    ids = sample(problems, rows)
    print("problems:", " ".join(ids), flush=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for pid in ids:
            for condition in CONDITIONS:
                problem = problems[pid]
                actions = plan_for(problem, condition, rows)
                record = execute_plan(problem, actions, scene_path=f"results/sim_scenes/{pid}.yaml")
                row = {"problem_id": pid, "n_blocks": problem["n"], "condition": condition,
                       "plan_length": len(actions), **record}
                writer.writerow(row)
                f.flush()
                print(f"{pid} {condition}: executed_ok={record['executed_ok']} reached_goal={record['reached_goal']} "
                      f"sim {record['sim_time_s']}s, wall {record['wall_time_s']}s {record['motion_failure']}",
                      flush=True)


def screenshot(path):
    """Save the RViz window (title contains sim.rviz) as an image."""
    window = subprocess.run(["xdotool", "search", "--name", "sim.rviz"], capture_output=True, text=True,
                            check=True).stdout.split()[0]
    subprocess.run(["import", "-window", window, str(path)], check=True)


def run_demo(problem, condition, rows):
    from sim.piper.sim_viz import SimVisualizer  # needs ROS 2 (rclpy) sourced

    actions = plan_for(problem, condition, rows)
    cfg, world, arm = make_sim(scene_from_state(from_dict(problem["initial"])))
    viz = SimVisualizer(cfg, arm)
    try:
        name = f"results/figures/sim_{problem['id']}_{condition}"
        time.sleep(5)  # let RViz receive the robot pose and the blocks
        screenshot(f"{name}_start.png")
        record = execute_plan(problem, actions, sim=(cfg, world, arm))
        print(record)
        time.sleep(5)
        screenshot(f"{name}_end.png")
    finally:
        viz.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="run one 3-block A* plan and print the result")
    parser.add_argument("--demo", metavar="PROBLEM_ID", help="run one plan in RViz and save start/end screenshots")
    parser.add_argument("--condition", choices=CONDITIONS, default="astar_strong", help="for --demo")
    args = parser.parse_args()

    problems = load_problems()
    cfg = make_sim({"sim": {"objects": []}})[0]
    unreachable = check_reach(cfg)
    if unreachable:
        sys.exit(f"the arm can't reach these slot heights (x, y, fingertip mm above the table): {unreachable}")
    print("reach check: every slot reachable from a bottom-block grasp up to the travel height", flush=True)

    if args.check:
        problem = problems["n03_p02"]
        print(execute_plan(problem, plan_for(problem, "astar_strong", {})))
    elif args.demo:
        run_demo(problems[args.demo], args.condition, llm_rows())
    else:
        run_sample(problems, llm_rows())


if __name__ == "__main__":
    main()
