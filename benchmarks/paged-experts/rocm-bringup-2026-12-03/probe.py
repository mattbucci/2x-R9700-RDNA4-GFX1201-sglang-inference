import json, sys, time, urllib.request
port, out = sys.argv[1], sys.argv[2]
P = ["Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
     "Explain how a hash map handles collisions, in about 150 words.",
     "List five prime numbers greater than 100 and show how you checked each.",
     "Summarize the causes of the French Revolution in one paragraph."]
rows = []
for p in P:
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": p}], "max_tokens": 512,
                       "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=600))
    dt = time.time() - t
    m = r["choices"][0]["message"]; n = r["usage"]["completion_tokens"]
    txt = (m.get("reasoning_content") or "") + "\n<<>>\n" + (m.get("content") or "")
    rows.append({"prompt": p, "tokens": n, "seconds": round(dt, 2), "tok_s": round(n / dt, 1), "text": txt})
    print(n, round(n / dt, 1), repr(txt[:80]))
json.dump(rows, open(out + ".tmp", "w"), indent=1)
import os; os.replace(out + ".tmp", out)
