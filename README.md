# Blocks World Planning: LLMs vs. A*

This project compares a classical search planner against two language models on the same Blocks World benchmark, then executes the resulting plans on a simulated AgileX PiPER robot arm. We generated 160 random problems (20 for each size from 3 to 10 blocks) in order to investigate how plan validity, plan optimality, and computation time change as the number of blocks grows.

Three planners were compared:

1. **A\*** with two admissible heuristics (`h_strong` and `h_plain`), as the baseline that is always valid and optimal.
2. **Qwen 3.5 4B**, run locally on a laptop CPU through Ollama, with thinking off and on.
3. **Claude Opus 5.5**, called through the Claude Code CLI in print mode with tools disabled, at high and low effort.

Both language models received the exact same prompt and system prompt, and every answer was checked by the same plan validator.

![Validity rate vs. number of blocks](docs/images/validity_vs_blocks.png)

*Fig. 1: Share of valid plans per problem size for each LLM condition.*

## Results

| Planner | Valid plans | Optimal plans | Mean time per problem (3 to 10 blocks) |
|---|---|---|---|
| A* `h_strong` | 160/160 | 160/160 | 0.0001s to 1.39s |
| A* `h_plain` | 154/160 | 154/160 | 0.0001s to 53.2s |
| Claude Opus 5.5, high effort | 160/160 | 160/160 | 3.8s to 11.9s |
| Claude Opus 5.5, low effort | 160/160 | 155/160 | 3.2s to 8.1s |
| Qwen 3.5 4B, thinking off | 90/160 | 85/160 | 4.2min to 43.3min |
| Qwen 3.5 4B, thinking on (5 problems, 3 blocks only) | 0/5 | 0/5 | 47.0min |

Claude produced a valid plan for every problem at both effort levels, and at high effort every plan was also optimal. At low effort, 5 of its 160 plans were valid but 2 to 4 actions longer than optimal. Qwen with thinking off was reliable up to 5 blocks (75% to 85% valid), but validity dropped to 25% at 10 blocks. Most of its failures came from running out of the 12,000-token output limit (47 truncated answers) rather than from illegal moves (19). With thinking on, Qwen used the whole 12,000-token budget on all 5 of the 3-block problems without giving an answer, so that condition was only run on a small sample.

![Mean time vs. number of blocks](docs/images/time_vs_blocks.png)

*Fig. 2: Mean time per problem (log scale). A\* with `h_strong` averages 1.39s at 10 blocks (14.4s for the slowest problem).*

![Qwen thinking-off failure types by size](docs/images/qwen_think_off_failures.png)

*Fig. 3: Qwen (thinking off) failure types per size. Truncation at the token limit is the main failure from 6 blocks up.*

![Mean output tokens vs. number of blocks](docs/images/output_tokens_vs_blocks.png)

*Fig. 4: Mean output tokens per problem. Qwen writes about 8 to 23 times more tokens than Claude, depending on the size and effort level.*

### A* heuristics

`h_plain` counts misplaced blocks. `h_strong` counts each misplaced resting block twice, plus 1 if a block is held, which is still admissible as a misplaced block needs at least a pickup and a place. Both return optimal plans, but `h_strong` expanded 89 times fewer nodes on average at 9 blocks (2,288 vs. 203,199), and up to 3,300 times fewer on a single problem. `h_plain` hit the 1,500,000-node limit on 6 of the 20 problems at 10 blocks.

![A* nodes expanded vs. number of blocks](docs/images/astar_nodes_vs_blocks.png)

*Fig. 5: Mean nodes expanded by A\* (log scale), counting solved searches only.*

### Executing plans on the simulated PiPER

Valid plans were executed on a simulated AgileX PiPER arm by a deterministic executor (no LLM involved). A sample of 24 runs (2 problems each at 3, 6, and 10 blocks, for A\*, Claude high, Claude low, and Qwen thinking off) all executed without a motion failure, and all ended in exactly the goal state when the block positions were read back from the simulation. The one non-optimal plan in the sample (Qwen, `n10_p05`, 26 actions vs. 20) took 393s of simulated arm time compared to 297s for the optimal plans.

| Start of `n10_p00` | End of `n10_p00` |
|---|---|
| ![Start of a 10-block run in RViz](docs/images/sim_n10_p00_astar_strong_start.png) | ![End of a 10-block run in RViz](docs/images/sim_n10_p00_astar_strong_end.png) |

*Fig. 6: A 10-block A\* plan in RViz, before and after execution.*

Pointing straight down, the PiPER can only lift its fingertip about 100mm above a table it stands on, which is not enough to clear a 10-block tower (300mm). For this reason, the simulated table sits 350mm below the arm base, as if the arm were mounted on a pedestal, which gives the arm enough vertical reach for a 345mm travel height.

## Using the repo

### Setup

The core package only needs the Python standard library. pytest and matplotlib are needed for the tests and the plots.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
```

All scripts are run from the repo root with `-m`, so Python can find the `blocksworld` package. Every script refuses to overwrite an existing results file.

### 1. Benchmark

`data/benchmark.jsonl` already holds the 160 problems (seed 5511), and every planner reads from it. `scripts/make_benchmark.py` regenerates it, but only if the file does not exist yet.

### 2. A*

```bash
.venv/bin/python -m scripts.run_astar                      # both heuristics, all sizes -> results/astar.csv
.venv/bin/python -m scripts.run_astar --sizes 3 4 5 --time-limit 60 --out results/astar_small.csv
```

Defaults are a 600s time limit and a 1,500,000-node limit per search. Run this first, as the other scripts read the optimal plan lengths from `results/astar.csv`.

### 3. Language models

Qwen needs [Ollama](https://ollama.com) running with the model pulled (`ollama pull qwen3.5:4b`). Claude needs the Claude Code CLI installed and logged in.

```bash
.venv/bin/python -m scripts.run_llm --agent qwen --think off     # -> results/qwen_think_off.csv
.venv/bin/python -m scripts.run_llm --agent claude --effort high # -> results/claude_effort_high.csv
.venv/bin/python -m scripts.run_llm --agent qwen --think on --sizes 3 --per-size 5
```

Problems run in round-robin order across sizes, so a run that is stopped early still covers every size evenly. Each raw response is saved to `results/raw/<agent>_<condition>/` before it is parsed, and rerunning the same command resumes where the last run stopped.

### 4. Analysis

```bash
.venv/bin/python -m scripts.analyze   # tables -> results/summary/, plots -> results/figures/
```

### 5. Simulation

The simulation needs NumPy, SciPy, OpenCV, and PyYAML from Ubuntu's apt packages (the versions ROS 2 Humble uses), so it runs with the system `python3` instead of the venv. It also needs the AgileX [`agx_arm_ros`](https://github.com/agilexrobotics/agx_arm_ros) workspace built in a folder named `agx_arm_ws` next to this repo (or anywhere, with `AGX_ARM_WS` pointing to it), for the arm's URDF.

```bash
python3 -m pytest tests/test_sim.py
python3 -m scripts.run_sim --check             # one 3-block plan, printed
python3 -m scripts.run_sim                     # the 24-run sample -> results/sim_execution.csv
sim/scripts/sim_viz.sh &                       # RViz (needs ROS 2 Humble sourced)
python3 -m scripts.run_sim --demo n10_p00      # runs one plan in RViz, saves start/end screenshots
```

The Docker setup in `sim/docker/` builds an image with ROS 2 Humble, RViz, and the arm description, and mounts this repo:

```bash
AGX_UID=$(id -u) AGX_GID=$(id -g) docker compose -f sim/docker/compose.yaml up -d --build
docker exec -it bw-piper-sim bash -c "python3 -m scripts.run_sim --check"
```

The container's display is available through noVNC at http://127.0.0.1:6081.

## Architecture

```
blocksworld/            pure Python, standard library only, never imports ROS or the sim
  state.py              immutable, hashable state
  actions.py            pickup / place: preconditions, effects, applicable actions
  generator.py          uniformly random states (Slaney & Thiébaux 2001)
  validator.py          simulates a plan, returns the failure type and step
  astar.py              A* graph search, h_plain and h_strong
  prompts.py            the one shared prompt template and system prompt
  parser.py             LLM answer -> list of actions
  agents/               qwen_ollama.py, claude_code.py
scripts/                make_benchmark, run_astar, run_llm, analyze, run_sim, probe_memory
sim/                    simulated PiPER execution (separate from blocksworld/)
  scene.py              10 table slots, state -> YAML scene, builds the sim world and arm
  executor.py           deterministic plan executor and reach check
  readback.py           sim block positions -> symbolic state
  piper/                sim layer copied from the lab's agentic-agx-piper repo
  config/ launch/ scripts/ docker/
tests/                  pytest, 38 tests
data/benchmark.jsonl    the 160 problems
```

```mermaid
flowchart LR
    G[generator.py] --> B[(benchmark.jsonl)]
    B --> A[astar.py]
    B --> P[prompts.py]
    P --> Q[Qwen via Ollama]
    P --> C[Claude via Claude Code]
    Q --> R[parser.py]
    C --> R
    A --> V[validator.py]
    R --> V
    V --> CSV[(results CSVs)]
    CSV --> AN[analyze.py]
    CSV --> X[sim executor]
    X --> RB[readback.py]
```

**Domain.** A state stores what each block rests on (`table` or another block) and what the gripper holds. There are two unit-cost actions: `pickup(X)`, which needs an empty gripper and a clear `X`, and `place(X, Y)`, which needs the gripper holding `X` and a clear `Y` (or the table). The same definitions are used by A\*, the validator, and the prompt.

**Benchmark generation.** Random stacking is biased towards certain shapes, so states are drawn uniformly instead. The number of towers is chosen with Lah-number weights, then the shuffled blocks are cut into that many towers, which makes every arrangement equally likely. The tests check this by reaching all 13 states at 3 blocks and all 73 at 4 blocks, and by checking a 13,000-sample histogram.

**A\*.** Graph search with an explored set and a best-cost table. Ties on f are broken by larger g first, then by insertion order. A time limit and a node limit return `timeout` or `node_limit` instead of hanging.

**Validator.** A plan is simulated step by step. The first violated precondition stops it and is recorded as `illegal_action` with the step number and reason, and a plan that runs but ends in the wrong state is recorded as `wrong_final_state`. The LLM harness adds `unparseable`, `truncated` (output limit reached), and `timeout`.

**LLM harness.** Both models get one shared system prompt and one user prompt (rules, preconditions, initial and goal states, the `PLAN`...`END` output format), with no mention of search, heuristics, or solutions. The parser accepts numbering, bullets, and any capitalization, and only scores the last `PLAN`...`END` block, as Qwen sometimes writes a draft plan before its final one. Qwen runs with a fixed seed, the model's default sampling, a 16,384-token context, and a 12,000-token output cap. Claude runs from an empty temporary folder with tools, MCP servers, skills, and user settings disabled, so nothing but the prompt reaches it. Each condition gets its own CSV and raw-output folder, and the script refuses to mix conditions in one file.

**Simulation executor.** `pickup(X)` opens the gripper, moves above `X` at the travel height, goes straight down to the middle of `X`, closes, and rises. `place(X, Y)` moves above the top of `Y` (or the first free table slot), goes down until `X` is 1mm above it, opens, and rises. Every move goes through the copied arm layer's inverse kinematics and safety checks, and the first move that fails is recorded as a motion failure. After the plan, the block positions are read back into a symbolic state and compared with the goal. Simulated execution time is counted from the arm's own 20ms motion steps at 50mm/s and 30deg/s, so it does not depend on how fast the computer is.

**Adapted code.** `sim/piper/` and the launch and Docker files come from the `agentic-agx-piper` repo (another project of mine). Only the simulated world, the arm interface, kinematics, safety checks, and the RViz bridge were copied, without its MoveIt planner or its LLM/MCP control layer. The small changes (a configurable table height and stacked starting blocks) are marked with `# blocksworld:` comments.

## Hardware

All language-model times were measured on a ThinkPad laptop with an Intel Core i5-8365U (4 cores, 8 threads), 15GiB of RAM, and no GPU, running Ubuntu 22.04. Qwen generated about 4.6 tokens/s on this CPU. Claude ran on Anthropic's servers, so its times include the network round trip.
