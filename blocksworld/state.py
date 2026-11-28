"""Blocks World state: what each block rests on, and what the hand holds."""

from dataclasses import dataclass


@dataclass(frozen=True)
class State:
    """An immutable, hashable Blocks World state.

    on: sorted (block, support) pairs, where support is "table" or a block name.
        A held block rests on nothing, so it does not appear in `on`.
    holding: the held block's name, or None if the hand is empty.
    """
    on: tuple
    holding: str | None = None


def make_state(on, holding=None):
    """Build a State from a {block: support} dict.

    Sorting the pairs means two equal arrangements always give equal States.
    """
    return State(tuple(sorted(on.items())), holding)


def blocks(state):
    """Sorted names of all blocks, including a held one."""
    names = [block for block, _ in state.on]
    if state.holding is not None:
        names.append(state.holding)
    return sorted(names)


def is_clear(state, x):
    """True if no block is on x and x is not held."""
    if state.holding == x:
        return False
    return all(support != x for _, support in state.on)


def towers(state):
    """Stacks as lists from bottom to top, ordered by bottom block. Skips a held block."""
    above = {support: block for block, support in state.on}
    stacks = []
    for block, support in state.on:
        if support == "table":
            stack = [block]
            while stack[-1] in above:
                stack.append(above[stack[-1]])
            stacks.append(stack)
    return stacks


def to_text(state):
    """Plain English, e.g. "C is on A. A is on the table. The hand is empty." """
    sentences = []
    for stack in towers(state):
        for i in range(len(stack) - 1, 0, -1):
            sentences.append(f"{stack[i]} is on {stack[i - 1]}.")
        sentences.append(f"{stack[0]} is on the table.")
    if state.holding is None:
        sentences.append("The hand is empty.")
    else:
        sentences.append(f"The hand is holding {state.holding}.")
    return " ".join(sentences)


def from_towers(stacks):
    """Build a hand-empty State from stacks listed bottom to top."""
    on = {}
    for stack in stacks:
        for i, block in enumerate(stack):
            on[block] = "table" if i == 0 else stack[i - 1]
    return make_state(on)


def to_dict(state):
    """JSON-friendly dict: {"on": {block: support}, "holding": name or None}."""
    return {"on": dict(state.on), "holding": state.holding}


def from_dict(d):
    """Inverse of to_dict."""
    return make_state(d["on"], d["holding"])
