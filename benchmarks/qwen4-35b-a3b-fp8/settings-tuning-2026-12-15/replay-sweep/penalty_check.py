#!/usr/bin/env python3
"""Do sampling penalties act on this boot (speculative decoding on)? usage: penalty_check.py <port>    exit 0 when they do
Greedy, thinking off, a prompt that asks for one word 80 times: with presence and frequency penalties the repeats
must drop."""
import json, sys, urllib.request
port = sys.argv[1]
def ask(extra):
    body = {"model": "x", "messages": [{"role": "user", "content": "Write the word apple 80 times separated by single spaces and nothing else."}], "max_completion_tokens": 220,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, **extra}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"].get("content") or ""
a, b, c = ask({}), ask({"presence_penalty": 2.0}), ask({"frequency_penalty": 1.5})
na, nb, nc = a.lower().count("apple"), b.lower().count("apple"), c.lower().count("apple")
ok = na >= 40 and (nb < 0.8 * na or nc < 0.8 * na) and (a != b) and (a != c)
print(json.dumps({"plain": a[-120:], "presence": b[-160:], "frequency": c[-160:]}))
print(f"penalty check: 'apple' count plain {na}, presence 2.0 {nb}, frequency 1.5 {nc}: {'OK' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
