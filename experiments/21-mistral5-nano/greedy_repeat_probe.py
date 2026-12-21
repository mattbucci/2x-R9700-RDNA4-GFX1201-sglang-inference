#!/usr/bin/env python3
"""Is greedy decoding repeatable on one server? Sends each prompt N times at temperature 0, flushing the prefix
cache before every request, with logprobs. Reports the distinct outputs per prompt and, for every run that differs
from the first, the first differing token with the top-2 logprob gap there in both runs: a gap near zero is a
numeric tie, a large gap means the two runs computed different distributions.

usage: greedy_repeat_probe.py --port 23334 --repeats 6 --out receipt.json [--no-flush]"""
import argparse, hashlib, json, time, urllib.request

PROMPTS = ["What is 17 + 25? Answer with the number only.",
           "List the prime numbers below 60, then give their sum.",
           "Write a Python function that merges two sorted lists without using sort, with a short test."]


def post(url, body, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else b"", headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334); ap.add_argument("--repeats", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=300); ap.add_argument("--no-flush", action="store_true")
    ap.add_argument("--label", default=""); ap.add_argument("--out", required=True)
    a = ap.parse_args(); base = f"http://127.0.0.1:{a.port}"
    model = json.loads(urllib.request.urlopen(base + "/v1/models", timeout=30).read())["data"][0]["id"]
    out = {"label": a.label, "model": model, "repeats": a.repeats, "flush": not a.no_flush, "prompts": []}
    for pi, prompt in enumerate(PROMPTS):
        runs = []
        for r in range(a.repeats):
            if not a.no_flush:
                # The server answers 400 while the previous request is still being retired: retry.
                for attempt in range(10):
                    try:
                        post(base + "/flush_cache", None, 60); break
                    except Exception:
                        time.sleep(2.0)
                else:
                    raise SystemExit("flush_cache kept failing")
                time.sleep(1.0)
            body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens, "temperature": 0,
                    "logprobs": True, "top_logprobs": 2}
            res = json.loads(post(base + "/v1/chat/completions", body)); c = res["choices"][0]; m = c["message"]
            text = (m.get("reasoning_content") or "") + "|" + (m.get("content") or "")
            toks = [(t["token"], t["logprob"], [x["logprob"] for x in t.get("top_logprobs", [])]) for t in ((c.get("logprobs") or {}).get("content") or [])]
            runs.append({"sha": hashlib.sha256(text.encode()).hexdigest()[:10], "completion_tokens": res.get("usage", {}).get("completion_tokens"),
                         "finish": c.get("finish_reason"), "tokens": toks, "text": text})
        shas = [x["sha"] for x in runs]; ref = runs[0]; diffs = []
        for r, run in enumerate(runs[1:], 1):
            if run["sha"] == ref["sha"]:
                continue
            a_t, b_t = ref["tokens"], run["tokens"]
            i = next((k for k in range(min(len(a_t), len(b_t))) if a_t[k][0] != b_t[k][0]), min(len(a_t), len(b_t)))
            gap = lambda t: (round(t[2][0] - t[2][1], 4) if len(t[2]) >= 2 else None)
            diffs.append({"run": r, "first_diff_token": i, "ref": a_t[i][0] if i < len(a_t) else None, "run_token": b_t[i][0] if i < len(b_t) else None,
                          "ref_top2_gap": gap(a_t[i]) if i < len(a_t) else None, "run_top2_gap": gap(b_t[i]) if i < len(b_t) else None,
                          "max_abs_logprob_diff_before": round(max([abs(a_t[k][1] - b_t[k][1]) for k in range(i)] or [0.0]), 5)})
        same_prefix_lp = max([abs(x["tokens"][k][1] - ref["tokens"][k][1]) for x in runs[1:] if x["sha"] == ref["sha"] for k in range(min(len(x["tokens"]), len(ref["tokens"])))] or [0.0])
        out["prompts"].append({"prompt": prompt, "shas": shas, "distinct": len(set(shas)), "diffs": diffs, "max_logprob_diff_among_identical": round(same_prefix_lp, 6),
                               "runs": [{k: v for k, v in x.items() if k != "tokens"} for x in runs]})
        print(f"prompt {pi + 1}: distinct {len(set(shas))} of {a.repeats} shas {shas} | logprob spread among identical texts {same_prefix_lp:.2e} | "
              + "; ".join(f"run {d['run']} differs at token {d['first_diff_token']} ({d['ref']!r} vs {d['run_token']!r}), top-2 gap {d['ref_top2_gap']} / {d['run_top2_gap']}, "
                          f"logprob drift before {d['max_abs_logprob_diff_before']}" for d in diffs), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
