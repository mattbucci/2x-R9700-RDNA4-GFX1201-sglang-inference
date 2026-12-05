import json, sys, time, urllib.request
port, out = sys.argv[1], sys.argv[2]
def ask(prompt, n):
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": n,
                       "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", body,
                                                                {"Content-Type": "application/json"}), timeout=600))
    dt = time.time() - t; m = r["choices"][0]["message"]
    return r["usage"]["completion_tokens"], dt, (m.get("content") or "") + (m.get("reasoning_content") or "")
ask("Say hi.", 8)
rows = []
for p in ["Write a 300-word story about a lighthouse keeper.", "Explain how TCP congestion control works."]:
    n, dt, txt = ask(p, 256)
    rows.append({"prompt": p, "tokens": n, "seconds": round(dt, 2), "tok_s": round(n / dt, 1), "head": txt[:200]})
json.dump(rows, open(out, "w"), indent=1)
print(" ".join(f"{r['tokens']}tok@{r['tok_s']}t/s" for r in rows))
