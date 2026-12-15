#!/usr/bin/env python3
"""Does a per-request thinking budget close the thought on this boot? usage: budget_check.py <port> <prompts dir>    exit 0 when it does
Replays one recorded stalled turn through /generate with max_thinking_tokens 300 and 1,200 new tokens: the thought
must close at or just past 300 tokens and an answer must follow."""
import glob, json, sys, urllib.request
port, d = sys.argv[1], sys.argv[2]
p = json.load(open(sorted(glob.glob(d + "/stall-*.json"), key=lambda f: json.load(open(f))["recorded"]["prompt_tokens"])[0]))
obj = p["obj"]; sp = {k: v for k, v in obj["sampling_params"].items() if v is not None}; sp["max_new_tokens"] = 1200
def gen(extra):
    body = {"input_ids": obj["input_ids"], "sampling_params": sp, "stream": False, "require_reasoning": obj.get("require_reasoning"), **extra}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1200)); r = r[0] if isinstance(r, list) else r
    ids = r.get("output_ids") or []
    return dict(think=ids.index(248069) if 248069 in ids else None, completion=r["meta_info"].get("completion_tokens"), after=(r.get("text") or "").split("</think>")[-1][:160] if 248069 in ids else None)
try:
    capped, free = gen({"max_thinking_tokens": 300}), gen({})
except Exception as e:
    body = ""
    try: body = e.read().decode()[:300]
    except Exception: pass
    print(f"budget check: request failed: {e} {body}: FAIL"); sys.exit(1)
ok = capped["think"] is not None and capped["think"] <= 320 and bool(capped["after"])
print(json.dumps({"prompt": p["name"], "budget_300": capped, "no_budget": free}))
print(f"budget check: thought closed at {capped['think']} tokens with a 300-token budget (no budget: {free['think']} of {free['completion']}): {'OK' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
