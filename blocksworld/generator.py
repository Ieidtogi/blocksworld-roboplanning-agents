"""Uniformly random Blocks World states and problems (Slaney & Thiebaux 2001)."""

import string
from math import comb, factorial

from blocksworld.state import from_towers


def lah(n, k):
    """Number of ways to arrange n labeled blocks into exactly k stacks."""
    return comb(n - 1, k - 1) * factorial(n) // factorial(k)


def random_state(n, rng):
    """A uniformly random arrangement of n blocks named A, B, C, ... (hand empty).

    Why this is uniform: shuffling the blocks and cutting the sequence at k-1
    random gaps produces each k-stack arrangement in exactly k! ways (one per
    order of its stacks), so all k-stack arrangements are equally likely.
    Choosing k with weight lah(n, k) then makes every arrangement equally likely.
    """
    names = list(string.ascii_uppercase[:n])
    k = rng.choices(range(1, n + 1), weights=[lah(n, k) for k in range(1, n + 1)])[0]
    rng.shuffle(names)
    cuts = sorted(rng.sample(range(1, n), k - 1))
    starts = [0] + cuts
    ends = cuts + [n]
    stacks = [names[s:e] for s, e in zip(starts, ends)]
    return from_towers(stacks)


def random_problem(n, rng):
    """Independent random initial and goal states; the goal is redrawn if equal."""
    initial = random_state(n, rng)
    goal = random_state(n, rng)
    while goal == initial:
        goal = random_state(n, rng)
    return initial, goal