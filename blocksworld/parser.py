"""Turn a model's final answer into a list of Actions."""

import re

from blocksworld.actions import Action

# One action per line, e.g. "pickup(A)", "3. place(A, table)", "- PLACE( a , b )".
# Optional numbering or bullet, then the action; any case, any spacing.
ACTION_LINE = re.compile(
    r"^(?:\d+[.):]|[-*])?\s*(pickup|place)\s*\(\s*([a-z]+)\s*(?:,\s*([a-z]+)\s*)?\)$",
    re.IGNORECASE)


def marker(line):
    """A line with spaces and markdown (* # `) removed, in upper case, e.g. '**Plan**' -> 'PLAN'."""
    return line.strip().strip("*#` ").upper()


def parse_plan(answer):
    """Return (actions, None), or (None, reason) if the answer can't be read.

    Reads the last PLAN ... END block, so an earlier draft in the answer is ignored.
    """
    lines = answer.splitlines()
    starts = [i for i, line in enumerate(lines) if marker(line) == "PLAN"]
    if not starts:
        return None, "no PLAN line"
    start = starts[-1]
    ends = [i for i in range(start + 1, len(lines)) if marker(lines[i]) == "END"]
    if not ends:
        return None, "no END line after PLAN"

    actions = []
    for line in lines[start + 1:ends[0]]:
        line = line.strip()
        if line == "" or line.startswith("```"):
            continue  # blank lines and code fences are fine
        match = ACTION_LINE.match(line)
        if match is None:
            return None, f"unparseable line: {line!r}"
        name, x, y = match.group(1).lower(), match.group(2).upper(), match.group(3)
        if name == "pickup" and y is None:
            actions.append(Action("pickup", x))
        elif name == "place" and y is not None:
            target = "table" if y.lower() == "table" else y.upper()
            actions.append(Action("place", x, target))
        else:
            return None, f"wrong number of arguments: {line!r}"
    return actions, None
