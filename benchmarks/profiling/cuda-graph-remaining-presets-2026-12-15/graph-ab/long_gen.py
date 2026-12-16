#!/usr/bin/env python3
"""One long greedy generation (thinking off) and its repetition statistics. usage: long_gen.py <port> <out.json> [tokens]"""
import json, sys, time, urllib.request
port, outp = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
base = f"http://127.0.0.1:{port}"
model = json.load(urllib.request.urlopen(base + "/v1/models", timeout=30))["data"][0]["id"]
body = {"model": model, "temperature": 0, "max_tokens": n, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "Write a detailed technical tutorial on implementing a B-tree in C: node layout, search, insertion with splits, "
                      "deletion with merges and borrowing, and how to test each operation. Include code and explain every step."}]}
t0 = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600))
dt = time.time() - t0
text = r["choices"][0]["message"].get("content") or ""; ct = r["usage"]["completion_tokens"]
w = text.split(); grams = [" ".join(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
lines = [l.strip() for l in text.splitlines() if l.strip()]; run = best = 0; prev = None
for l in lines:
    run = run + 1 if l == prev else 1; best = max(best, run); prev = l
out = dict(completion_tokens=ct, seconds=round(dt, 1), tok_s=round(ct / dt, 2), finish=r["choices"][0].get("finish_reason"), chars=len(text),
           unique_4gram_ratio=round(len(set(grams)) / max(1, len(grams)), 3), longest_repeated_line_run=best,
           non_ascii_share=round(sum(ord(c) > 127 for c in text) / max(1, len(text)), 4), text=text)
json.dump(out, open(outp, "w"), indent=1)
print(f"{ct} tokens in {dt:.0f} s ({ct / dt:.1f} tok/s), finish {out['finish']}, unique 4-gram ratio {out['unique_4gram_ratio']}, "
      f"longest repeated line run {best}, non-ASCII share {out['non_ascii_share']}")
