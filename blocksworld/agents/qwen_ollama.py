"""Ask Qwen 3.5 4B, running locally in Ollama, for a plan (thinking on or off)."""

import json
import urllib.request

from blocksworld.prompts import SYSTEM_PROMPT

URL = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:4b"
NUM_CTX = 16384  # Ollama's default (4096) is too small for the thinking
SEED = 5511
TIMEOUT_S = 3600


def ask(prompt, num_predict=12000, think=True):
    """Send one prompt and return the answer, thinking, token counts and settings.

    Sampling (temperature, top_k, top_p, presence_penalty) is left at the model's
    defaults. Raises TimeoutError if no full response arrives within TIMEOUT_S.
    """
    options = {"num_ctx": NUM_CTX, "num_predict": num_predict, "seed": SEED}
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": prompt}],
        "think": think,  # False turns thinking off
        "stream": False,  # one JSON reply once generation is done
        "options": options,
    }
    request = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        data = json.load(response)

    return {
        "answer": data["message"].get("content", ""),
        "thinking": data["message"].get("thinking", ""),
        # done_reason is "length" when num_predict cut the output off.
        "truncated": data.get("done_reason") == "length",
        "model_id": data["model"],
        "input_tokens": data.get("prompt_eval_count"),
        "output_tokens": data.get("eval_count"),  # thinking + answer
        "settings": {"model": MODEL, "think": think, "options": options},
        "raw": data,  # includes Ollama's durations (in nanoseconds)
    }
