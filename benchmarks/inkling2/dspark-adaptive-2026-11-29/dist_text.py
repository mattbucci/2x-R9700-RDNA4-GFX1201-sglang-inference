"""T=1 (model default sampling) samples of one prompt, 8 concurrent so the batch sits in the no-draft tier, no logprobs
(a logprob request takes the drafting path). Records the first 6 words of the reasoning text."""
import json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
port, n_samples, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
base = f"http://127.0.0.1:{port}"
def one(i):
    req = {"model": "x", "messages": [{"role": "user", "content": "Name one animal. Answer with a single word."}], "max_tokens": 12}
    r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(req).encode(), {"Content-Type": "application/json"}), timeout=600))
    m = r["choices"][0]["message"]
    return ((m.get("reasoning_content") or "") + " " + (m.get("content") or "")).split()[:6]
with ThreadPoolExecutor(8) as ex:
    rows = list(ex.map(one, range(n_samples)))
json.dump(rows, open(out, "w")); print("samples", len(rows), "example", rows[0])
