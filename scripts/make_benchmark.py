"""Write the fixed benchmark: 20 random problems for each size from 3 to 10 blocks.

Run once from the repo root:  python -m scripts.make_benchmark
It refuses to overwrite an existing benchmark.
"""

import json
import random
import sys
from pathlib import Path

from blocksworld.generator import random_problem
from blocksworld.state import to_dict

SEED = 5511
SIZES = range(3, 11)
PER_SIZE = 20
PATH = Path("data/benchmark.jsonl")


def main():
    if PATH.exists():
        sys.exit(f"{PATH} already exists; the benchmark is never regenerated.")
    rng = random.Random(SEED)  # one generator for the whole file
    PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PATH, "w") as f:
        for n in SIZES:
            for i in range(PER_SIZE):
                initial, goal = random_problem(n, rng)
                problem = {"id": f"n{n:02d}_p{i:02d}", "n": n,
                           "initial": to_dict(initial), "goal": to_dict(goal)}
                f.write(json.dumps(problem) + "\n")
    print(f"Wrote {len(SIZES) * PER_SIZE} problems to {PATH}")


if __name__ == "__main__":
    main()
