#!/usr/bin/env python3
"""Live check of the context-limit 400s against oh-my-pi's overflow patterns (issue 75).

test_context_overflow_wording.py renders the messages from the server's source; this sends the two requests to a
running server and reads what comes back:

  1. a prompt longer than the context window;
  2. a prompt that fits, with max_tokens that does not.

Both must answer HTTP 400 with a message oh-my-pi reads as a context overflow (it then compacts and retries;
on any other text the session ends). Neither request reaches the model, so the check takes seconds.

Run: python scripts/test/overflow_wording_live.py --port 23334
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_context_overflow_wording import is_overflow  # noqa: E402


def call(base: str, path: str, body=None, timeout: float = 600.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as err:
        text = err.read().decode("utf-8", "replace")
        try:
            return err.code, json.loads(text)
        except ValueError:
            return err.code, {"message": text}


def message_of(doc) -> str:
    if isinstance(doc, dict):
        if isinstance(doc.get("error"), dict):
            return str(doc["error"].get("message", ""))
        return str(doc.get("message", ""))
    return str(doc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    base = f"http://{a.host}:{a.port}"
    status, models = call(base, "/v1/models")
    if status != 200 or not models.get("data"):
        print(f"OVERFLOW WORDING FAIL: /v1/models answered {status}")
        return 1
    card = models["data"][0]
    model, ctx = card["id"], int(card.get("max_model_len") or 0)
    if ctx <= 0:
        print("OVERFLOW WORDING FAIL: the server reports no max_model_len")
        return 1
    ok = True
    # One short word is at least one token in every tokenizer served here: ctx + 64 words cannot fit.
    cases = (
        ("prompt longer than the context", "alpha " * (ctx + 64), 16),
        ("prompt fits, max_tokens does not", "Say hello.", ctx),
    )
    for name, prompt, max_tokens in cases:
        status, doc = call(base, "/v1/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
        })
        text = message_of(doc)
        good = status == 400 and is_overflow(text)
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {name}: HTTP {status}, read as overflow {is_overflow(text)}: {text[:200]!r}")
    print(f"OVERFLOW WORDING {'PASS' if ok else 'FAIL'} (model {model}, context {ctx})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
