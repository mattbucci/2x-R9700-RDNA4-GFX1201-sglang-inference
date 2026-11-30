#!/usr/bin/env python3
"""Gate for the prefill NaN guard: a server booted with SGLANG_RDNA4_PREFILL_NAN_INJECT=N poisons one prefill.
Pass 1 sends distinct prompts one at a time; pass 2 repeats them. With the guard the poisoned request must fail
with an error and its repeat must run cold (nothing of it cached) and succeed; every other repeat must hit the cache.
With the guard off (control) no request fails and the poisoned prefill is cached like any other."""
import argparse, json, os, urllib.request, urllib.error

TOPICS = ["tides", "glaciers", "looms", "beehives", "railways", "lichens", "sundials", "volcanoes", "harbours", "orchards"]


def ask(port, model, text):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 8, "temperature": 0}
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.load(r); code = r.status
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        return {"status": e.code, "error": raw[:300]}
    if "choices" not in d:
        return {"status": code, "error": json.dumps(d)[:300]}
    u = d.get("usage") or {}
    c = d["choices"][0]
    return {"status": code, "finish": c.get("finish_reason"), "prompt_tokens": u.get("prompt_tokens"),
            "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": u.get("completion_tokens"),
            "error": None if c.get("finish_reason") != "abort" else json.dumps(c)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--expect", choices=["guard", "control"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model = json.load(urllib.request.urlopen(f"http://localhost:{a.port}/v1/models"))["data"][0]["id"]
    prompts = [f"{t.capitalize()} notes. " + " ".join(f"Fact {i} about {t} is recorded in ledger {i * 7 + k}." for i in range(60))
               + f" In one word, what are these notes about?" for k, t in enumerate(TOPICS)]
    first = [ask(a.port, model, p) for p in prompts]
    second = [ask(a.port, model, p) for p in prompts]
    failed = [i for i, r in enumerate(first) if r.get("error")]
    hit = lambda r: (r.get("cached_tokens") or 0) >= 0.8 * (r.get("prompt_tokens") or 1e9)
    if a.expect == "guard":
        ok = (len(failed) == 1 and all(not r.get("error") for r in second)
              and not hit(second[failed[0]])
              and all(hit(r) for i, r in enumerate(second) if i != failed[0]))
    else:
        ok = not failed and all(not r.get("error") for r in second) and all(hit(r) for r in second)
    out = {"expect": a.expect, "verdict": "pass" if ok else "fail", "failed_first_pass": failed, "first": first, "second": second}
    json.dump(out, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
    print(f"{a.expect}: {out['verdict']}  failed={failed}  "
          + " ".join(f"{(r.get('cached_tokens') or 0)}/{r.get('prompt_tokens')}" if not r.get('error') else "ERR" for r in second))
    if failed:
        print("  error:", first[failed[0]]["error"][:200])


main()
