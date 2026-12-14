#!/usr/bin/env python3
"""Does a request shaped like oh-my-pi's (no reasoning effort named) get the server's default effort on this boot?
usage: effort_check.py <port> <expected effort>      exit 0 when it does
Per prompt, three greedy requests: as omp sends it, with the expected effort named, and with `high` named; plus one
request with thinking off, which must answer (HTTP 400 before patch 170). The boot passes when the expected effort
reasons clearly less than `high` in total (under 0.8x) and the unnamed requests sit nearer the expected effort."""
import json, sys, urllib.request
port, want = sys.argv[1], sys.argv[2]
PROMPTS = [
 "A function merges overlapping intervals but returns [[1,4],[2,5]] for input [[2,5],[1,4]] and [[1,10]] for [[1,3],[2,6],[8,10]]. List every bug that could produce both symptoms together, decide which single line is most likely wrong, and give the corrected function in Python.",
 "Five people A to E sit in a row. A is not at an end. B is somewhere left of C. D is next to E. C is not next to A. E is not at the left end. List every valid seating order and prove that no other exists.",
 "A cache uses LRU eviction with capacity 3. Operations: put(1), put(2), get(1), put(3), put(4), get(2), put(5), get(1), get(3), put(6). State the cache contents after every operation, then say what changes if eviction is LFU with LRU tie-breaking.",
]
def ask(p, effort, thinking=True, max_tokens=12000):
    body = {"model": "x", "messages": [{"role": "user", "content": p}], "max_completion_tokens": max_tokens, "temperature": 0,
            "enable_thinking": thinking, "preserve_thinking": True, "chat_template_kwargs": {"preserve_thinking": True}}
    if effort: body["reasoning_effort"] = effort
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    m = r["choices"][0]["message"]; u = r.get("usage") or {}
    return {"reasoning_chars": len(m.get("reasoning_content") or ""), "content_chars": len(m.get("content") or ""), "completion_tokens": u.get("completion_tokens"), "prompt_tokens": u.get("prompt_tokens")}
try:
    off = ask(PROMPTS[2], None, thinking=False, max_tokens=1500); off_ok = off["reasoning_chars"] == 0 and off["content_chars"] > 0
except Exception as e:
    off, off_ok = {"error": str(e)[:120]}, False
tot = {"unnamed": 0, want: 0, "high": 0}; rows = []
for p in PROMPTS:
    row = {"unnamed": ask(p, None), want: ask(p, want), "high": ask(p, "high")}
    for k in tot: tot[k] += row[k]["reasoning_chars"]
    rows.append(row)
ok = off_ok and tot[want] < 0.8 * tot["high"] and abs(tot["unnamed"] - tot[want]) < abs(tot["unnamed"] - tot["high"])
print(json.dumps({"thinking_off": off, "rows": rows}))
print(f"effort check: reasoning chars over 3 prompts unnamed {tot['unnamed']}, {want} {tot[want]}, high {tot['high']}; thinking-off request {'answers without a thought' if off_ok else 'FAILED ' + json.dumps(off)[:140]}: {'OK' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
