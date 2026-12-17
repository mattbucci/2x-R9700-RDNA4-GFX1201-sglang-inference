#!/usr/bin/env python3
"""Reasoning length by effort on three reasoning prompts (those of effort_check.py), greedy, and thinking off once.
usage: effort_table.py <port> <out.json> [efforts=unnamed,xhigh,high,low]   Four requests at a time."""
import importlib.util, json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
port, out = sys.argv[1], sys.argv[2]
efforts = (sys.argv[3] if len(sys.argv) > 3 else "unnamed,xhigh,high,low").split(",")
src = open("/data/qwen4-work/effort/effort_check.py").read()
PROMPTS = eval(src[src.index("PROMPTS = [") + len("PROMPTS = "):src.index("]\ndef ask") + 1])
def ask(job):
    i, effort = job
    body = {"model": "x", "messages": [{"role": "user", "content": PROMPTS[i]}], "max_completion_tokens": 12000, "temperature": 0,
            "enable_thinking": True, "preserve_thinking": True, "chat_template_kwargs": {"preserve_thinking": True}}
    if effort != "unnamed": body["reasoning_effort"] = effort
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=2400)); m = r["choices"][0]["message"]; u = r.get("usage") or {}
        return dict(prompt=i, effort=effort, reasoning_chars=len(m.get("reasoning_content") or ""), content_chars=len(m.get("content") or ""),
                    completion_tokens=u.get("completion_tokens"), finish=r["choices"][0].get("finish_reason"))
    except Exception as e:
        return dict(prompt=i, effort=effort, error=str(e)[:160])
jobs = [(i, e) for i in range(len(PROMPTS)) for e in efforts]
with ThreadPoolExecutor(4) as ex: rows = list(ex.map(ask, jobs))
json.dump(rows, open(out, "w"), indent=1)
for e in efforts:
    rs = [r for r in rows if r["effort"] == e]
    print(f"effort {e}: reasoning chars {[r.get('reasoning_chars') for r in rs]} sum {sum(r.get('reasoning_chars') or 0 for r in rs)} | completion tokens {[r.get('completion_tokens') for r in rs]} | finish {[r.get('finish') or 'ERR' for r in rs]}")
