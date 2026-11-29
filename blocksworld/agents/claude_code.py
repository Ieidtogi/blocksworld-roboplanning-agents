"""Ask Claude Opus 5.5 for a plan through the Claude Code CLI (print mode, no tools)."""

import json
import subprocess
import tempfile

from blocksworld.prompts import SYSTEM_PROMPT

MODEL = "claude-opus-5-5"
TIMEOUT_S = 3600
FLAGS = [
    "-p", "--output-format", "json",       # print mode, one JSON result
    "--model", MODEL,                      # pinned model (effort is added per call)
    "--tools", "",                         # no built-in tools
    "--strict-mcp-config",                 # no MCP servers
    "--disable-slash-commands",            # no skills
    "--safe-mode",                         # no CLAUDE.md, plugins, hooks or agents
    "--setting-sources", "local",          # skip ~/.claude/settings.json (the temp dir has no local settings)
    "--no-session-persistence",            # don't save the session
    "--system-prompt", SYSTEM_PROMPT,      # same system prompt as Qwen
]


def ask(prompt, effort="high"):
    """Send one prompt at the given effort ("high" or "low"); return the answer, tokens and settings.

    Runs in a fresh empty directory so no project files are loaded. The prompt goes
    in on stdin. Raises TimeoutError on timeout, RuntimeError if the call fails.
    """
    command = ["claude", *FLAGS, "--effort", effort]
    with tempfile.TemporaryDirectory() as empty_dir:
        try:
            done = subprocess.run(command, input=prompt, capture_output=True,
                                  text=True, cwd=empty_dir, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise TimeoutError(f"no response within {TIMEOUT_S} s")
    if done.returncode != 0:
        raise RuntimeError(f"claude exited with {done.returncode}: {done.stderr or done.stdout}")
    data = json.loads(done.stdout)
    if data.get("is_error"):
        raise RuntimeError(f"claude reported an error: {data.get('result')}")

    usage = data["usage"]  # tokens of the main (answering) model
    # modelUsage can also list a small helper model used by the CLI itself;
    # the answering model is the one that wrote the most output tokens.
    model_id = max(data["modelUsage"], key=lambda m: data["modelUsage"][m]["outputTokens"])
    return {
        "answer": data.get("result", ""),
        "thinking": "",  # print-mode JSON doesn't include the thinking text
        "truncated": data.get("stop_reason") == "max_tokens",
        "model_id": model_id,
        "input_tokens": (usage["input_tokens"] + usage["cache_creation_input_tokens"]
                         + usage["cache_read_input_tokens"]),
        "output_tokens": usage["output_tokens"],  # thinking + answer
        "settings": {"command": command},
        "raw": data,
    }
