#!/usr/bin/env python3
"""Is a cold prefill reproducible on one server boot? The probe's cold rows (a prefix of a document sampled right
behind a flush, in the probe's order) repeated, each row's top-K list against the list most repeats returned.

    cold_repro.py scripts/eval PORT [--repeats 10] [--out receipt.json]
"""
import argparse, json, sys, time
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe_dir")
    ap.add_argument("port", type=int)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--cold-every", type=int, default=16)
    ap.add_argument("--model-dir", default="/data/models/Inkling-2-Mini")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, a.probe_dir)
    import inkling2_loopcd_probe as P
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    base = f"http://127.0.0.1:{a.port}"
    encode = lambda messages, tools: tok(
        tok.apply_chat_template(messages, tools=tools, tokenize=False), add_special_tokens=False)["input_ids"]
    rows = []
    for name, (tools, messages) in P.DOCS.items():
        ids = encode(messages, tools)
        rows += [(name, cut, ids[:cut]) for cut in range(len(encode(messages[:1], tools)) + 5, len(ids), a.cold_every)]
    seen, order, t0 = {}, [], time.time()
    for rep in range(a.repeats):
        for name, cut, ids in rows:
            P.post(base, "/flush_cache")
            r = P.generate(base, ids)
            assert r["cached"] == 0, r["cached"]
            key = json.dumps(r["top"][0])
            seen.setdefault((name, cut), Counter())[key] += 1
            order.append((rep, name, cut, key))
        print(f"repeat {rep}: {sum(len(c) > 1 for c in seen.values())} of {len(rows)} rows hold more than one list "
              f"({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)
    out = {"repeats": a.repeats, "rows": len(rows), "cold_prefills": len(order), "deviating_prefills": 0, "deviations": []}
    for rep, name, cut, key in order:
        modal = seen[(name, cut)].most_common(1)[0][0]
        if key != modal:
            d = P.delta(json.loads(modal), json.loads(key))
            out["deviating_prefills"] += 1
            out["deviations"].append({"repeat": rep, "doc": name, "cut": cut, "tv": round(d[0], 5),
                                      "head_logprob": round(d[1], 5),
                                      "best_token_equal": json.loads(modal)[0][0] == json.loads(key)[0][0],
                                      "lists_of_this_row": sorted(seen[(name, cut)].values(), reverse=True)})
    out["rows_with_a_deviation"] = sum(len(c) > 1 for c in seen.values())
    print(json.dumps({k: v for k, v in out.items() if k != "deviations"}))
    for d in out["deviations"]:
        print(" ", json.dumps(d))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
