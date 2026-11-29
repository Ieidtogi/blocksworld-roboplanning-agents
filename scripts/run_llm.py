"""Ask a language model to solve benchmark problems and log one CSV row per problem.

Run from the repo root, e.g.:
    python -m scripts.run_llm --agent qwen --think off
    python -m scripts.run_llm --agent claude --effort low --sizes 3 6 10 --per-size 2 --out results/pilot.csv
Each condition (qwen: think on/off; claude: effort high/low) gets its own CSV and raw folder,
by default results/<agent>_<condition>.csv and results/raw/<agent>_<condition>/.
Problems already in the CSV are skipped, so an interrupted run can simply be restarted.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from blocksworld.agents import claude_code, qwen_ollama
from blocksworld.parser import parse_plan
from blocksworld.prompts import SYSTEM_PROMPT, build_prompt
from blocksworld.state import from_dict
from blocksworld.validator import validate

COLUMNS = ["problem_id", "n_blocks", "agent", "condition", "model_id", "valid", "failure_type",
           "failing_step", "plan_length", "optimal_length", "opt_ratio", "time_s",
           "nodes_expanded", "truncated", "raw_output_path",
           "input_tokens", "output_tokens", "tokens_per_s"]


def round_robin(problems, sizes, per_size):
    """Problem 0 of every size, then problem 1 of every size, and so on."""
    by_size = {n: [p for p in problems if p["n"] == n][:per_size] for n in sizes}
    return [by_size[n][i] for i in range(per_size) for n in sizes if i < len(by_size[n])]


def optimal_lengths(path="results/astar.csv"):
    """problem_id -> optimal plan length, from the A* (h_strong) results."""
    with open(path) as f:
        return {r["problem_id"]: int(r["plan_length"]) for r in csv.DictReader(f)
                if r["heuristic"] == "h_strong" and r["status"] == "solved"}


def ask_and_save(agent, condition, ask, prompt, problem_id, raw_path):
    """Ask the model, timing the call, and save the raw record before any parsing."""
    start = time.perf_counter()
    try:
        response, error = ask(prompt), None
    except TimeoutError as e:
        response, error = None, f"timeout: {e}"
    record = {"problem_id": problem_id, "agent": agent, "condition": condition,
              "system_prompt": SYSTEM_PROMPT,
              "prompt": prompt, "time_s": round(time.perf_counter() - start, 2),
              "error": error, "response": response}
    raw_path.write_text(json.dumps(record, indent=1))
    return record


def make_row(problem, agent, condition, record, optimal, raw_path):
    """Classify the response (timeout, truncated, unparseable, or validator result)."""
    initial, goal = from_dict(problem["initial"]), from_dict(problem["goal"])
    response = record["response"] or {}
    row = {"problem_id": problem["id"], "n_blocks": problem["n"], "agent": agent,
           "condition": condition,
           "model_id": response.get("model_id", ""), "valid": False,
           "time_s": record["time_s"], "truncated": response.get("truncated", ""),
           "raw_output_path": str(raw_path), "optimal_length": optimal,
           "input_tokens": response.get("input_tokens"),
           "output_tokens": response.get("output_tokens")}
    if row["output_tokens"]:
        row["tokens_per_s"] = round(row["output_tokens"] / record["time_s"], 2)

    if record["error"]:
        row["failure_type"] = "timeout"
    elif response["truncated"]:
        row["failure_type"] = "truncated"
    else:
        actions, error = parse_plan(response["answer"])
        if error:
            row["failure_type"] = "unparseable"
        else:
            result = validate(initial, goal, actions)
            row.update(valid=result.valid, failure_type=result.failure_type,
                       failing_step=result.failing_step, plan_length=result.plan_length)
            if result.valid and optimal:
                row["opt_ratio"] = round(result.plan_length / optimal, 4)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["qwen", "claude"], required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(range(3, 11)))
    parser.add_argument("--per-size", type=int, default=20)
    parser.add_argument("--think", choices=["on", "off"], help="Qwen only (default on)")
    parser.add_argument("--effort", choices=["high", "low"], help="Claude only (default high)")
    parser.add_argument("--out", type=Path, help="default: results/<agent>_<condition>.csv")
    parser.add_argument("--num-predict", type=int, default=12000, help="Qwen output token limit")
    args = parser.parse_args()

    if args.agent == "qwen":
        if args.effort:
            sys.exit("--effort is for claude only")
        think = args.think or "on"
        condition = f"think_{think}"
    else:
        if args.think:
            sys.exit("--think is for qwen only")
        effort = args.effort or "high"
        condition = f"effort_{effort}"

    out = args.out or Path(f"results/{args.agent}_{condition}.csv")
    raw_dir = Path("results/raw") / out.stem  # results/qwen.csv -> results/raw/qwen/
    raw_dir.mkdir(parents=True, exist_ok=True)

    def ask(prompt):
        if args.agent == "qwen":
            return qwen_ollama.ask(prompt, num_predict=args.num_predict, think=(think == "on"))
        return claude_code.ask(prompt, effort=effort)

    with open("data/benchmark.jsonl") as f:
        problems = round_robin([json.loads(line) for line in f], args.sizes, args.per_size)
    optimal = optimal_lengths()
    done = set()
    if out.exists():
        with open(out) as f:
            rows = list(csv.DictReader(f))
        # Never mix conditions in one file.
        if any(r.get("condition") != condition for r in rows):
            sys.exit(f"{out} holds rows from another condition (or none); use a different --out.")
        done = {r["problem_id"] for r in rows}
    todo = [p for p in problems if p["id"] not in done]
    print(f"{args.agent} {condition}: {len(problems)} problems, {len(done & {p['id'] for p in problems})} already done, "
          f"{len(todo)} to run -> {out}", flush=True)

    new_file = not out.exists()
    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        run_start = time.perf_counter()
        for k, problem in enumerate(todo, start=1):
            raw_path = raw_dir / f"{problem['id']}.json"
            if raw_path.exists():  # asked before, but the run stopped before writing the row
                record = json.loads(raw_path.read_text())
            else:
                prompt = build_prompt(from_dict(problem["initial"]), from_dict(problem["goal"]))
                record = ask_and_save(args.agent, condition, ask, prompt, problem["id"], raw_path)
            row = make_row(problem, args.agent, condition, record, optimal.get(problem["id"]), raw_path)
            writer.writerow(row)
            f.flush()

            elapsed = time.perf_counter() - run_start
            left = elapsed / k * (len(todo) - k)
            status = "valid" if row["valid"] else row["failure_type"]
            print(f"[{k}/{len(todo)}] {problem['id']} {status} len={row.get('plan_length', '-')} "
                  f"(opt {row['optimal_length']}) out={row['output_tokens']} tok {row['time_s']:.0f}s"
                  f" | elapsed {elapsed / 60:.0f}m, ~{left / 60:.0f}m left", flush=True)


if __name__ == "__main__":
    main()
