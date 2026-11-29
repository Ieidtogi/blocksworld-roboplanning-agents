"""The single prompt sent to both language models."""

from blocksworld.state import blocks, to_text

# Both models get this same short system prompt (it replaces Claude Code's default one).
SYSTEM_PROMPT = "You are a helpful assistant."

TEMPLATE = """Solve this Blocks World problem.

Blocks: {blocks}. They sit on a table that has room for any number of blocks.
A block is clear if no block is on top of it and it is not being held.

There are two actions. Each action counts as one step.
- pickup(X): pick up block X. Allowed only if the hand is empty and X is clear.
- place(X, Y): put the held block X on Y, where Y is "table" or another block.
  Allowed only if the hand is holding X, and Y is the table or a clear block. Y cannot be X.

Initial state: {initial}
Goal state: {goal}

The final state must match the goal state exactly: every block on the stated support,
and the hand empty.

Give a valid plan that reaches the goal state with as few actions as possible.
Write your final answer as one action per line, between a line "PLAN" and a line "END".
This example only shows the format:
PLAN
pickup(X)
place(X, table)
END"""


def build_prompt(initial, goal):
    """The user prompt for one problem."""
    return TEMPLATE.format(blocks=", ".join(blocks(initial)),
                           initial=to_text(initial), goal=to_text(goal))
