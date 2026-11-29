#!/usr/bin/env python3
"""Restored-state probe for hybrid presets (issue #37): teacher-forced input logprobs after a prefix-cache hit
against a cold prefill of the same token ids.

Cold prefill hands the recurrent state from one chunk to the next, so a hit that restores the state at a cold
chunk boundary and prefills the identical next chunk repeats the cold arithmetic: it must match bit for bit. A
difference there is a wrong stored or restored state. Restore points off the cold chunk grid change the chunk
partition and give the legitimate numerical spread for comparison.

  cold P: flush, /generate ids with logprob_start_len = P (the first point twice: the floor)
  hit P:  flush, /generate ids[:P] (primes the cache), /generate ids with logprob_start_len = P (match capped at P)
Keep tokens - P to a few thousand: the logits of every compared position are materialized in fp32.

Per restore point: tokens compared, exactly equal share, first differing position, max and mean |delta logprob|,
summed NLL difference, the first generated token's top-5 delta, and the server's cached-token count (the hit is
only real when it equals P). Writes a JSON receipt.
"""
import argparse, json, statistics, sys, urllib.request


def post(base, path, body=None, timeout=3600):
    req = urllib.request.Request(base + path, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw.strip().startswith(b"{") or raw.strip().startswith(b"[") else raw


def generate(base, ids, start=None, new_tokens=1):
    body = {"input_ids": ids, "sampling_params": {"max_new_tokens": new_tokens, "temperature": 0}}
    if start is not None:
        body |= {"return_logprob": True, "logprob_start_len": start, "top_logprobs_num": 5}
    r = post(base, "/generate", body); post.last = r
    m = r["meta_info"]
    lps = [x[0] for x in m.get("input_token_logprobs") or []]
    top = {t[1]: t[0] for t in (m.get("output_top_logprobs") or [[]])[0]} if start is not None else {}
    generate.last_output = post.last.get("output_ids") or []
    return lps, top, m.get("cached_tokens")


def compare(ref, got):
    n = min(len(ref), len(got))
    pairs = [(a, b) for a, b in zip(ref[:n], got[:n]) if a is not None and b is not None]
    d = [abs(a - b) for a, b in pairs]
    first = next((i for i, x in enumerate(d) if x != 0), None)
    return {"tokens": len(d), "exact_share": round(sum(x == 0 for x in d) / len(d), 4) if d else None,
            "first_diff_offset": first, "max_abs": round(max(d), 4) if d else None,
            "mean_abs": round(statistics.fmean(d), 5) if d else None,
            "nll_diff_sum": round(sum(a - b for a, b in pairs), 3)}


def top_delta(a, b):
    common = set(a) & set(b)
    return round(max(abs(a[t] - b[t]) for t in common), 4) if common else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--model-dir", required=True, help="tokenizer source")
    ap.add_argument("--haystack", default="benchmarks/quality/haystack-platypus.txt")
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--restore", default="24576,20480,20500", help="comma list of restore points")
    ap.add_argument("--decode-prime", type=int, default=0,
                    help="prime by generating this many greedy tokens after ids[:P]; the probe ids become ids[:P] + those "
                         "tokens + the original continuation, so the hit restores a decode-produced state")
    ap.add_argument("--cold-only", action="store_true", help="cold runs only (cross-boot or chunk-size control)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    text = open(a.haystack).read()[: a.tokens * 8]
    ids = tok(text, add_special_tokens=False)["input_ids"]
    while len(ids) < a.tokens:
        ids = ids + ids
    ids = ids[:a.tokens]
    base = f"http://127.0.0.1:{a.port}"
    points = [int(x) for x in a.restore.split(",")]
    out = {"tokens": a.tokens, "restore_points": points, "decode_prime": a.decode_prime, "floor": {}, "hits": {},
           "raw": {}}
    for i, p in enumerate(points):
        seq, start = ids, p
        if a.decode_prime:
            post(base, "/flush_cache"); generate(base, ids[:p], None, a.decode_prime)
            gen = generate.last_output[: a.decode_prime]
            seq = (ids[:p] + gen + ids[p:])[: a.tokens]
            start = p + len(gen)
            out.setdefault("generated", {})[str(p)] = gen
        post(base, "/flush_cache"); cold, ctop, _ = generate(base, seq, start)
        out["raw"][f"cold{p}"] = cold
        if i == 0:
            post(base, "/flush_cache"); cold2, ctop2, _ = generate(base, seq, start)
            out["floor"] = compare(cold, cold2) | {"first_token_top5_delta": top_delta(ctop, ctop2)}
            print("floor", json.dumps(out["floor"]), flush=True)
        out["raw"][f"cold{p}_top"] = ctop
        if a.cold_only:
            continue
        post(base, "/flush_cache")
        generate(base, seq[:p], None, a.decode_prime or 1)
        lps, top, cached = generate(base, seq, start)
        r = compare(cold, lps) | {"cached_tokens": cached, "first_token_top5_delta": top_delta(ctop, top)}
        out["hits"][str(p)] = r; out["raw"][f"hit{p}"] = lps
        print("hit", p, json.dumps(r), flush=True)
    open(a.out, "w").write(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
