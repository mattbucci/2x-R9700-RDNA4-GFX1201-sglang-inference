#!/usr/bin/env python3
"""n concurrent chat requests, 256 completion tokens each (ignore_eos, temperature 0): total and per-request tok/s.

    conc.py PORT 1,4,8,16,32 [--reasoning-effort none] [--out receipt.json]

Default reasoning writes thinking rows for most of the budget; `--reasoning-effort none` writes answer rows only
(the rows LoopCD guides on Inkling 2).
"""
import argparse, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

TOPICS = ["B-trees", "TCP congestion control", "garbage collection", "the CAP theorem", "Raft consensus",
          "GPU memory hierarchies", "LSM trees", "virtual memory", "SIMD vectorization", "lock-free queues",
          "bloom filters", "consistent hashing", "Paxos", "copy-on-write", "JIT compilation", "cache coherence"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port", type=int)
    ap.add_argument("levels")
    ap.add_argument("--reasoning-effort", default="")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}/v1/chat/completions"

    def one(i):
        body = {"model": "x", "messages": [{"role": "user", "content": f"Explain {TOPICS[i % len(TOPICS)]} in detail, request {i}."}],
                "max_tokens": a.tokens, "temperature": 0, "ignore_eos": True}
        if a.reasoning_effort:
            body["reasoning_effort"] = a.reasoning_effort
        r = json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
        message = r["choices"][0]["message"]
        return r["usage"]["completion_tokens"], len(message.get("reasoning_content") or ""), len(message.get("content") or "")

    one(0)
    rows = []
    for n in [int(x) for x in a.levels.split(",")]:
        t0 = time.time()
        with ThreadPoolExecutor(n) as ex:
            got = list(ex.map(one, range(n)))
        dt = time.time() - t0
        toks = sum(g[0] for g in got)
        rows.append({"requests": n, "tok_per_s": round(toks / dt, 1), "per_request": round(toks / dt / n, 1), "tokens": toks,
                     "seconds": round(dt, 2), "reasoning_chars": sum(g[1] for g in got), "content_chars": sum(g[2] for g in got)})
        print(f"n={n:3d}: {toks / dt:7.1f} tok/s total, {toks / dt / n:6.1f} per request ({toks} tokens, {dt:.1f} s, "
              f"{rows[-1]['reasoning_chars']} reasoning / {rows[-1]['content_chars']} content chars)", flush=True)
    if a.out:
        json.dump({"label": a.label, "reasoning_effort": a.reasoning_effort or None, "tokens": a.tokens, "temperature": 0,
                   "ignore_eos": True, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
