#!/usr/bin/env python3
"""Where does a repeated greedy request first stop being the same? Sends one prompt N times at temperature 0 with
logprobs, flushing the prefix cache before every request, and compares every run to the first token by token:
position 0 is computed by the prefill alone, later positions add decode steps.

usage: logprob_repeat_probe.py --port 23334 --repeats 8 --max-tokens 24 --out receipt.json"""
import argparse, json, time, urllib.request

PROMPT = "List the prime numbers below 60, then give their sum."


def post(url, body, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else b"", headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334); ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=24); ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--pad-words", type=int, default=0, help="prepend this many filler words: a longer prefill")
    ap.add_argument("--label", default=""); ap.add_argument("--out", required=True)
    a = ap.parse_args(); base = f"http://127.0.0.1:{a.port}"
    model = json.loads(urllib.request.urlopen(base + "/v1/models", timeout=30).read())["data"][0]["id"]
    prompt = (" ".join(f"item{i % 97}" for i in range(a.pad_words)) + "\n\n" if a.pad_words else "") + a.prompt
    runs = []
    for r in range(a.repeats):
        for attempt in range(10):  # 400 while the previous request is still being retired
            try:
                post(base + "/flush_cache", None, 120); break
            except Exception:
                time.sleep(2)
        else:
            raise SystemExit("flush_cache kept failing")
        time.sleep(1.0)
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens, "temperature": 0, "logprobs": True, "top_logprobs": 5}
        res = json.loads(post(base + "/v1/chat/completions", body)); c = res["choices"][0]
        toks = [[t["token"], t["logprob"], [[x["token"], x["logprob"]] for x in t.get("top_logprobs", [])]] for t in ((c.get("logprobs") or {}).get("content") or [])]
        runs.append({"prompt_tokens": res.get("usage", {}).get("prompt_tokens"), "tokens": toks})
    ref = runs[0]["tokens"]; n = min(len(x["tokens"]) for x in runs)
    per_pos = []
    for k in range(n):
        same_text = [x for x in runs if [t[0] for t in x["tokens"][:k + 1]] == [t[0] for t in ref[:k + 1]]]
        diffs = [abs(x["tokens"][k][1] - ref[k][1]) for x in same_text[1:]]
        tops = {json.dumps(x["tokens"][k][2]) for x in same_text}
        per_pos.append({"pos": k, "runs_with_same_text_so_far": len(same_text), "max_abs_logprob_diff": round(max(diffs or [0.0]), 6), "distinct_top5": len(tops)})
    first = next((p["pos"] for p in per_pos if p["distinct_top5"] > 1 or p["max_abs_logprob_diff"] > 0), None)
    texts = ["".join(t[0] for t in x["tokens"]) for x in runs]
    out = {"label": a.label, "model": model, "repeats": a.repeats, "prompt_tokens": runs[0]["prompt_tokens"], "positions_compared": n,
           "first_position_with_a_difference": first, "distinct_texts": len(set(texts)), "per_position": per_pos, "runs": runs}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"prompt tokens {runs[0]['prompt_tokens']}, {a.repeats} runs, {n} positions: distinct texts {len(set(texts))}; first position with a difference {first}; "
          f"position 0: distinct top-5 {per_pos[0]['distinct_top5']}, max logprob diff {per_pos[0]['max_abs_logprob_diff']}; "
          f"max diff by position {[p['max_abs_logprob_diff'] for p in per_pos[:12]]}", flush=True)


if __name__ == "__main__":
    main()
