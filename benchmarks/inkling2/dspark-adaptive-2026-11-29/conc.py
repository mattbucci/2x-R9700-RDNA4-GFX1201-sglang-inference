"""n concurrent requests, 256 completion tokens each (ignore_eos), varied short prompts: total and per-request tok/s."""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
port, ns = int(sys.argv[1]), [int(x) for x in sys.argv[2].split(",")]
base = f"http://127.0.0.1:{port}"
topics = ["B-trees", "TCP congestion control", "garbage collection", "the CAP theorem", "Raft consensus", "GPU memory hierarchies",
          "LSM trees", "virtual memory", "SIMD vectorization", "lock-free queues", "bloom filters", "consistent hashing",
          "Paxos", "copy-on-write", "JIT compilation", "cache coherence"]
def one(i):
    body = {"model": "x", "messages": [{"role": "user", "content": f"Explain {topics[i % len(topics)]} in detail, request {i}."}],
            "max_tokens": 256, "temperature": 0, "ignore_eos": True}
    r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    return r["usage"]["completion_tokens"]
one(0)
out = {}
for n in ns:
    t0 = time.time()
    with ThreadPoolExecutor(n) as ex:
        toks = sum(ex.map(one, range(n)))
    dt = time.time() - t0
    out[n] = round(toks / dt, 1)
    print(f"n={n:3d}: {toks / dt:7.1f} tok/s total, {toks / dt / n:6.1f} per request ({toks} tokens, {dt:.1f} s)", flush=True)
print("JSON", json.dumps(out))
