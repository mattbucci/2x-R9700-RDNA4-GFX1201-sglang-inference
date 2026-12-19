#!/usr/bin/env python3
"""Draft acceptance on recorded agent turns, for an A/B that changes only the drafter.
usage: turn_accept.py <port> <prompts dir> <out.json> [--greedy-new 256] [--sampled-new 1024] [--limit N]
       turn_accept.py --compare <control.json> <treatment.json> [--out compare.json]
Each prompt (extract_stalls.py) is the server's own request object of a recorded omp turn, replayed as exact token
ids through /generate. Per prompt: a 1-token request prefills the prefix; a second checks it is served from cache;
then one greedy continuation (temperature 0, --greedy-new tokens) and one with the recorded sampling parameters
(--sampled-new tokens), one request at a time. The server reports completion tokens and verify count per request,
so accept length = completion tokens / verify count; cycle ms = request seconds / verify count (the prefix is
cached, so a request is decode only). Pooled accept length = all completion tokens / all verify counts. The compare
pairs prompts by name: greedy text identity (the target model is the same, so greedy text should match where
numerics allow), accept length per prompt (wins, sign test), and pooled ratios by mode and by depth band."""
import argparse, glob, hashlib, json, math, sys, time, urllib.request


def post(url, body, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return out[0] if isinstance(out, list) else out


def gen(url, obj, sampling, max_new, timeout=1800):
    sp = {k: v for k, v in (obj.get("sampling_params") or {}).items() if v is not None}
    sp.update(sampling or {})
    sp["max_new_tokens"] = max_new
    body = {"input_ids": obj["input_ids"], "sampling_params": sp, "stream": False}
    if obj.get("require_reasoning") is not None:
        body["require_reasoning"] = obj["require_reasoning"]
    t0 = time.time()
    r = post(url + "/generate", body, timeout)
    return r, time.time() - t0


def band(n):
    return "short (<48K)" if n < 48000 else "medium (48-80K)" if n < 80000 else "deep (>=80K)"


def collect(a):
    url = f"http://127.0.0.1:{a.port}"
    files = sorted(glob.glob(a.prompts + "/stall-*.json")) + sorted(glob.glob(a.prompts + "/control-*.json")) + sorted(glob.glob(a.prompts + "/edit-*.json"))
    if a.limit:
        files = files[:a.limit]
    rows, t_start = [], time.time()
    for i, f in enumerate(files):
        p = json.load(open(f))
        obj, name = p["obj"], p["name"]
        row = dict(prompt=name, kind=p["kind"], prompt_tokens=len(obj["input_ids"]))
        try:
            _, s1 = gen(url, obj, {"temperature": 0}, 1)
            r2, s2 = gen(url, obj, {"temperature": 0}, 1)
            row.update(prefill_s=round(s1, 1), cached=(r2.get("meta_info") or {}).get("cached_tokens"))
            for mode, sampling, n in (("greedy", {"temperature": 0}, a.greedy_new), ("sampled", None, a.sampled_new)):
                r, secs = gen(url, obj, sampling, n)
                m = r.get("meta_info") or {}
                ct, vc = m.get("completion_tokens") or 0, m.get("spec_verify_ct") or 0
                fr = m.get("finish_reason"); fr = fr.get("type") if isinstance(fr, dict) else fr
                row[mode] = dict(completion_tokens=ct, verify_ct=vc, accept=round(ct / vc, 4) if vc else None,
                                 seconds=round(secs, 3), cycle_ms=round(1000 * secs / vc, 2) if vc else None,
                                 tok_s=round(ct / secs, 2) if secs else None, finish=fr,
                                 text_sha=hashlib.sha256((r.get("text") or "").encode()).hexdigest()[:16])
        except Exception as e:
            row["error"] = str(e)[:300]
        rows.append(row)
        g, s = row.get("greedy") or {}, row.get("sampled") or {}
        print(f"[{i+1}/{len(files)}] {name} {row['prompt_tokens']} tokens | prefill {row.get('prefill_s')} s, cached {row.get('cached')} | "
              f"greedy accept {g.get('accept')} cycle {g.get('cycle_ms')} ms | sampled accept {s.get('accept')} cycle {s.get('cycle_ms')} ms"
              f"{' | ERROR ' + row['error'] if 'error' in row else ''} | {(time.time() - t_start) / 60:.0f} min", flush=True)
    summ = {}
    for mode in ("greedy", "sampled"):
        ok = [r[mode] for r in rows if r.get(mode) and r[mode]["verify_ct"]]
        ct, vc, sec = sum(x["completion_tokens"] for x in ok), sum(x["verify_ct"] for x in ok), sum(x["seconds"] for x in ok)
        summ[mode] = dict(prompts=len(ok), accept=round(ct / vc, 4) if vc else None, cycle_ms=round(1000 * sec / vc, 2) if vc else None,
                          tok_s=round(ct / sec, 2) if sec else None)
    print("POOLED " + " | ".join(f"{m}: accept {v['accept']} cycle {v['cycle_ms']} ms {v['tok_s']} tok/s over {v['prompts']}" for m, v in summ.items()), flush=True)
    json.dump(dict(rows=rows, summary=summ, greedy_new=a.greedy_new, sampled_new=a.sampled_new), open(a.out, "w"), indent=1)
    return 0 if all(v["prompts"] for v in summ.values()) else 1


def sign_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def compare(a):
    C, T = (json.load(open(f)) for f in a.compare)
    c = {r["prompt"]: r for r in C["rows"]}; t = {r["prompt"]: r for r in T["rows"]}
    common = [k for k in c if k in t]
    out = dict(control=a.compare[0], treatment=a.compare[1], prompts=len(common))
    for mode in ("greedy", "sampled"):
        pairs = [(c[k], t[k]) for k in common if (c[k].get(mode) or {}).get("verify_ct") and (t[k].get(mode) or {}).get("verify_ct")]
        wins = sum(y[mode]["accept"] > x[mode]["accept"] for x, y in pairs); losses = sum(y[mode]["accept"] < x[mode]["accept"] for x, y in pairs)
        def pooled(rs):
            ct, vc, sec = (sum(r[mode][f] for r in rs) for f in ("completion_tokens", "verify_ct", "seconds"))
            return dict(accept=round(ct / vc, 4), cycle_ms=round(1000 * sec / vc, 2), tok_s=round(ct / sec, 2))
        bands = {}
        for b in ("short (<48K)", "medium (48-80K)", "deep (>=80K)"):
            ps = [(x, y) for x, y in pairs if band(x["prompt_tokens"]) == b]
            if ps:
                pc, pt = pooled([x for x, _ in ps]), pooled([y for _, y in ps])
                bands[b] = dict(n=len(ps), control=pc, treatment=pt, accept_ratio=round(pt["accept"] / pc["accept"], 4), tok_s_ratio=round(pt["tok_s"] / pc["tok_s"], 4))
        if not pairs:
            print(f"{mode}: no paired prompts"); continue
        pc, pt = pooled([x for x, _ in pairs]), pooled([y for _, y in pairs])
        row = dict(n=len(pairs), treatment_wins=wins, control_wins=losses, sign_p=round(sign_p(wins, losses), 5), control=pc, treatment=pt,
                   accept_ratio=round(pt["accept"] / pc["accept"], 4), tok_s_ratio=round(pt["tok_s"] / pc["tok_s"], 4), bands=bands)
        if mode == "greedy":
            row["same_text"] = sum(x[mode]["text_sha"] == y[mode]["text_sha"] for x, y in pairs)
        out[mode] = row
        print(f"{mode}: accept {pc['accept']} -> {pt['accept']} (x{row['accept_ratio']}), tok/s {pc['tok_s']} -> {pt['tok_s']} (x{row['tok_s_ratio']}), "
              f"cycle {pc['cycle_ms']} -> {pt['cycle_ms']} ms | treatment higher on {wins} of {len(pairs)}, lower on {losses} (sign p {sign_p(wins, losses):.2g})"
              + (f" | same greedy text {row['same_text']} of {len(pairs)}" if mode == "greedy" else ""))
        for b, v in bands.items():
            print(f"   {b:16s} n {v['n']:2d}: accept {v['control']['accept']} -> {v['treatment']['accept']} (x{v['accept_ratio']}), tok/s x{v['tok_s_ratio']}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?"); ap.add_argument("prompts", nargs="?"); ap.add_argument("outfile", nargs="?")
    ap.add_argument("--greedy-new", type=int, default=256); ap.add_argument("--sampled-new", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--compare", nargs=2, metavar=("CONTROL", "TREATMENT")); ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.compare:
        sys.exit(compare(a))
    a.out = a.outfile
    sys.exit(collect(a))
