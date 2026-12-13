"""Summarize all results: tables go to results/summary/, plots to results/figures/.

Run from the repo root:
    python -m scripts.analyze
Reads results/astar.csv and every LLM file named results/<agent>_<condition>.csv
(e.g. results/qwen_think_off.csv). Pilot files are not included.
"""

import csv
import re
from collections import Counter
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt

LLM_FILE = re.compile(r"^(qwen|claude)_(think_on|think_off|effort_high|effort_low)$")
LABELS = {"claude_effort_high": "Claude, high effort", "claude_effort_low": "Claude, low effort",
          "qwen_think_off": "Qwen, thinking off", "qwen_think_on": "Qwen, thinking on"}
FAILURES = ["illegal_action", "wrong_final_state", "unparseable", "truncated", "timeout", "other"]
# Marker and line style per series, so the plots read in black and white.
STYLES = [("o", "-"), ("s", "--"), ("^", "-."), ("D", ":"), ("v", (0, (5, 1)))]
# Fill and hatch per failure type, in the same order as FAILURES.
BAR_STYLES = [("white", "//"), ("white", ".."), ("white", "xx"), ("lightgrey", ""),
              ("white", "**"), ("white", "--")]
SUMMARY, FIGURES = Path("results/summary"), Path("results/figures")


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def avg(values):
    """Mean rounded to 4 places, or "" if there is nothing to average."""
    values = list(values)
    return round(mean(values), 4) if values else ""


def summarize_llm(name, rows):
    """One summary row per size for one condition."""
    table = []
    for n in sorted({int(r["n_blocks"]) for r in rows}):
        tries = [r for r in rows if int(r["n_blocks"]) == n]
        valid = [r for r in tries if r["valid"] == "True"]
        optimal = [r for r in valid if float(r["opt_ratio"]) == 1.0]
        failures = Counter(r["failure_type"] for r in tries if r["valid"] != "True")
        assert set(failures) <= set(FAILURES), failures
        row = {"condition": name, "n_blocks": n, "attempts": len(tries), "valid": len(valid),
               "validity_rate": round(len(valid) / len(tries), 4),
               "mean_opt_ratio_valid": avg(float(r["opt_ratio"]) for r in valid),
               "pct_optimal_all": round(100 * len(optimal) / len(tries), 1),  # of all attempts
               "mean_time_s_all": avg(float(r["time_s"]) for r in tries),
               "mean_time_s_valid": avg(float(r["time_s"]) for r in valid),
               # a timeout has no token count, so it is left out of this mean
               "mean_output_tokens": avg(int(r["output_tokens"]) for r in tries if r["output_tokens"])}
        row.update({f: failures[f] for f in FAILURES})
        table.append(row)
    return table


def thresholds(name, table):
    """Largest size with validity >= 90% and first size with validity < 50% ("" if none)."""
    return {"condition": name,
            "sizes_tested": " ".join(str(r["n_blocks"]) for r in table),
            "largest_size_validity_ge_90": max((r["n_blocks"] for r in table
                                                if r["validity_rate"] >= 0.9), default=""),
            "first_size_validity_lt_50": min((r["n_blocks"] for r in table
                                              if r["validity_rate"] < 0.5), default="")}


def summarize_astar(rows):
    """One summary row per heuristic and size."""
    table = []
    for h in ["h_strong", "h_plain"]:
        for n in sorted({int(r["n_blocks"]) for r in rows}):
            tries = [r for r in rows if r["heuristic"] == h and int(r["n_blocks"]) == n]
            solved = [r for r in tries if r["status"] == "solved"]
            status = Counter(r["status"] for r in tries)
            table.append({"heuristic": h, "n_blocks": n, "attempts": len(tries),
                          "solved": len(solved),
                          "mean_nodes_solved": avg(int(r["nodes_expanded"]) for r in solved),
                          "max_nodes": max(int(r["nodes_expanded"]) for r in tries),
                          "mean_time_s_all": avg(float(r["time_s"]) for r in tries),
                          "timeout": status["timeout"], "node_limit": status["node_limit"]})
    return table


def write_csv(path, table):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def line_plot(series, ylabel, filename, log=False, dodge=0.0):
    """series: list of (label, table, column). Each table row gives one point (n_blocks, column).

    dodge shifts each series sideways by that many blocks, so identical lines stay visible.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, ((label, table, column), (marker, line)) in enumerate(zip(series, STYLES)):
        shift = (i - (len(series) - 1) / 2) * dodge
        points = [(r["n_blocks"] + shift, r[column]) for r in table if r[column] != ""]
        ax.plot(*zip(*points), marker=marker, linestyle=line, color="black",
                markerfacecolor="white", label=label)
    ax.set(xlabel="Number of blocks", ylabel=ylabel, xticks=range(3, 11))
    if log:
        ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    save(fig, filename)


def failure_bars(table, filename):
    """Stacked bars: failure-type counts per size for one condition."""
    fig, ax = plt.subplots(figsize=(6, 4))
    sizes = [r["n_blocks"] for r in table]
    bottom = [0] * len(table)
    for failure, (fill, hatch) in zip(FAILURES, BAR_STYLES):
        counts = [r[failure] for r in table]
        if any(counts):
            ax.bar(sizes, counts, bottom=bottom, color=fill, edgecolor="black",
                   hatch=hatch, label=failure)
            bottom = [b + c for b, c in zip(bottom, counts)]
    attempts = table[0]["attempts"]
    ax.set(xlabel="Number of blocks", ylabel=f"Failed problems (of {attempts})",
           xticks=sizes, yticks=range(0, attempts + 1, 2), ylim=(0, attempts))
    ax.legend(loc="upper left")
    save(fig, filename)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    SUMMARY.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    llm = {p.stem: summarize_llm(p.stem, read(p))
           for p in sorted(Path("results").glob("*.csv")) if LLM_FILE.match(p.stem)}
    astar_rows = read("results/astar.csv")
    astar = summarize_astar(astar_rows)
    strong = [r for r in astar if r["heuristic"] == "h_strong"]
    plain = [r for r in astar if r["heuristic"] == "h_plain"]

    write_csv(SUMMARY / "llm_by_size.csv", [row for table in llm.values() for row in table])
    write_csv(SUMMARY / "llm_thresholds.csv", [thresholds(name, t) for name, t in llm.items()])
    write_csv(SUMMARY / "astar_by_size.csv", astar)

    series = lambda column: [(LABELS.get(name, name), t, column) for name, t in llm.items()]
    line_plot(series("validity_rate"), "Validity rate", "validity_vs_blocks", dodge=0.08)
    unsolved = sum(r["attempts"] - r["solved"] for r in plain)
    line_plot([("A*, h_strong", strong, "mean_nodes_solved"),
               (f"A*, h_plain (solved only; {unsolved} unsolved)", plain, "mean_nodes_solved")],
              "Mean nodes expanded", "astar_nodes_vs_blocks", log=True)
    line_plot(series("mean_time_s_all") + [("A*, h_strong", strong, "mean_time_s_all")],
              "Mean time per problem (s)", "time_vs_blocks", log=True)
    failure_bars(llm["qwen_think_off"], "qwen_think_off_failures")
    line_plot(series("mean_output_tokens"), "Mean output tokens", "output_tokens_vs_blocks")

    for name, table in llm.items():
        print(thresholds(name, table))
    print(f"Tables in {SUMMARY}/, figures in {FIGURES}/")


if __name__ == "__main__":
    main()
