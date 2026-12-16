#!/usr/bin/env python3
"""Replay recorded agent sessions against one server, so every arm of a cache A/B meets the same load.

usage: sessions_replay.py <port> <trace.json> <out.json> [--time-scale 1.0] [--pool N] [--label x] [--seed 1]
           [--timeout 1800]

The trace (session_trace.py) holds, per shard, the sessions it ran and per turn the wait before the request, the
prompt tokens and the output tokens. One thread per shard runs its sessions in order through the native /generate
endpoint with token ids: a system prefix shared by all sessions, then filler unique to the session, grown turn by
turn to the recorded prompt size; each request is forced to the recorded output length (ignore_eos). With history
"strip" the next prompt continues from the previous prompt (the output is dropped, as a scaffold drops a thought);
with "keep" the returned token ids stay in the prompt. A recorded prompt that shrinks by more than 2,048 tokens is
replayed as a compaction: system prefix plus new filler.

Prompts depend only on the trace and the seed, so two boots see identical token ids unless "keep" outputs differ.
Each turn records the server's prompt, cached and completion token counts and the first-token wait. Summary: wall
time, summed session time, cold turns (first token after 4 s or more on a prompt of 12,000 tokens or more),
re-reads (under half of such a prompt served from cache, past a session's first turn), and the cold turns by the
load at the time (the live sessions' latest prompts summed, as a share of --pool).
"""
import argparse, json, random, sys, threading, time, urllib.request

WORDS = ("time year people way day man thing woman life child world school state family student group country "
         "problem hand part place case week company system program question work government number night point home "
         "water room mother area money story fact month lot right study book eye job word business issue side kind "
         "head house service friend father power hour game line end member law car city community name president "
         "team minute idea kid body information back parent face others level office door health person art war "
         "history party result change morning reason research girl guy moment air teacher force education foot boy "
         "age policy music market sense nation plan college interest death experience effect class control field "
         "development role effort rate heart drug show leader light voice wife police mind price report decision "
         "son view relationship town road arm difference value building action season society tax director position "
         "player record paper space ground form event official matter center couple site project activity star table "
         "need court oil situation cost industry figure street image phone data picture practice piece land product "
         "doctor wall patient worker news test movie north love step window").split()


def post(port, path, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def generate(port, ids, n_out, timeout):
    """One streamed /generate call: (first-token s, total s, output ids, meta_info, complete)."""
    body = {"input_ids": ids, "stream": True,
            "sampling_params": {"max_new_tokens": n_out, "ignore_eos": True, "temperature": 0}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = None; chunks = []; meta = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                o = json.loads(data)
            except ValueError:
                continue
            if "error" in o and "meta_info" not in o:
                raise RuntimeError(str(o["error"])[:200])
            got = o.get("output_ids") or []
            if got and first is None:
                first = time.time() - t0
            chunks.append(got); meta = o.get("meta_info") or meta
    total = time.time() - t0
    n = meta.get("completion_tokens")
    last = chunks[-1] if chunks else []
    flat = [i for c in chunks for i in c]
    if n is not None and len(last) == n:
        ids_out, ok = last, True          # cumulative chunks
    elif n is not None and len(flat) == n:
        ids_out, ok = flat, True          # incremental chunks
    else:
        ids_out, ok = (last if len(last) >= len(flat) / 2 else flat), False
    return first, total, ids_out, meta, ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("port", type=int); p.add_argument("trace"); p.add_argument("out")
    p.add_argument("--time-scale", type=float, default=1.0); p.add_argument("--pool", type=int, default=0)
    p.add_argument("--label", default=""); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--timeout", type=float, default=1800.0)
    a = p.parse_args()
    trace = json.load(open(a.trace)); meta = trace["meta"]; history = meta["history"]
    model = json.load(urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=30))["data"][0]["id"]
    tok = post(a.port, "/v1/tokenize", {"model": model, "prompt": [" " + w for w in WORDS], "add_special_tokens": False}, 120)["tokens"]
    vocab = [t for t in tok if 1 <= len(t) <= 3]
    assert len(vocab) >= 100, f"only {len(vocab)} usable words from /v1/tokenize"
    pool = a.pool
    print(f"model {model}, {len(vocab)} filler words, history {history}, {meta['sessions']} sessions, {meta['turns']} turns, "
          f"{meta['shards']} shards, time scale {a.time_scale}", flush=True)

    def filler(rng, n):
        out = []
        while len(out) < n:
            out.extend(rng.choice(vocab))
        return out[:n]

    sys_ids = filler(random.Random(a.seed * 7919), meta["system_tokens"])
    rows = []; lock = threading.Lock(); live = {}; t_run = [None]
    by_shard = {}
    for s in trace["sessions"]:
        by_shard.setdefault(s["shard"], []).append(s)
    for k in by_shard:
        by_shard[k].sort(key=lambda s: s["order"])

    def fresh(rng, target):
        return sys_ids + filler(rng, target - len(sys_ids)) if target > len(sys_ids) else sys_ids[:max(16, target)]

    def shard(k):
        for s in by_shard[k]:
            rng = random.Random(f"{a.seed}:{s['id']}")
            ids = fresh(rng, s["turns"][0][1])
            sid = s["id"]; t_first = None; t_done = None
            for i, (gap, prompt, n_out, _rec) in enumerate(s["turns"]):
                time.sleep(gap * a.time_scale)
                with lock:
                    live[sid] = len(ids)
                    load = sum(live.values())
                row = dict(session=sid, shard=k, turn=i, t=round(time.time() - t_run[0], 2), sent=len(ids), want_out=n_out, live_sum=load)
                t_first = t_first if t_first is not None else time.time()
                try:
                    first, total, out_ids, mi, ok = generate(a.port, ids, n_out, a.timeout)
                    row.update(ttft_s=round(first, 3) if first is not None else None, total_s=round(total, 3),
                               prompt_tokens=mi.get("prompt_tokens"), cached_tokens=mi.get("cached_tokens"),
                               completion_tokens=mi.get("completion_tokens"), ids_ok=ok)
                except Exception as e:  # noqa: BLE001 - a failed turn is recorded, the session goes on
                    row.update(error=f"{type(e).__name__}: {e}"[:200]); out_ids = []
                t_done = time.time()
                with lock:
                    rows.append(row)
                    if len(rows) % 50 == 0:
                        print(f"[{time.time() - t_run[0]:7.0f} s] {len(rows)} turns", flush=True)
                if i + 1 < len(s["turns"]):
                    target = s["turns"][i + 1][1]
                    base = ids + out_ids if history == "keep" else ids
                    if target >= len(base):
                        ids = base + filler(rng, target - len(base))
                    elif target >= len(base) - 2048 and target >= len(sys_ids):
                        ids = base[:target]
                    else:
                        ids = fresh(rng, target)
            with lock:
                live.pop(sid, None)
                rows.append(dict(session=sid, shard=k, session_s=round(t_done - t_first, 2), end=True))
            time.sleep(s.get("tail_s", 0.0) * a.time_scale)

    threads = [threading.Thread(target=shard, args=(k,)) for k in sorted(by_shard)]
    t_run[0] = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - t_run[0]

    T = [r for r in rows if "turn" in r]; ends = [r for r in rows if r.get("end")]
    good = [r for r in T if "error" not in r and r.get("ttft_s") is not None]
    deep = [r for r in good if (r.get("prompt_tokens") or 0) >= 12000]
    cold = [r for r in deep if r["ttft_s"] >= 4.0]
    reread = [r for r in deep if r["turn"] > 0 and r.get("cached_tokens") is not None and r["cached_tokens"] < 0.5 * r["prompt_tokens"]]
    ttfts = sorted(r["ttft_s"] for r in good)

    def q(v, x):
        return v[min(len(v) - 1, int(x * len(v)))] if v else None

    pt = sum(r.get("prompt_tokens") or 0 for r in good); ct = sum(r.get("cached_tokens") or 0 for r in good)
    summary = dict(label=a.label, trace=meta, time_scale=a.time_scale, wall_s=round(wall, 1), sessions=len(ends),
                   session_s_sum=round(sum(r["session_s"] for r in ends), 1), turns=len(T), errors=len(T) - len(good),
                   id_mismatches=sum(1 for r in good if not r.get("ids_ok")),
                   size_mismatches=sum(1 for r in good if r.get("prompt_tokens") != r["sent"]),
                   output_short=sum(1 for r in good if r.get("completion_tokens") != r["want_out"]),
                   request_s_sum=round(sum(r["total_s"] for r in good), 1), ttft_s_sum=round(sum(ttfts), 1),
                   ttft_p50=q(ttfts, .5), ttft_p90=q(ttfts, .9), ttft_max=ttfts[-1] if ttfts else None,
                   deep_turns=len(deep), cold_turns=len(cold), cold_wait_s=round(sum(r["ttft_s"] for r in cold), 1),
                   rereads=len(reread), reread_tokens=sum(r["prompt_tokens"] - r["cached_tokens"] for r in reread),
                   prompt_tokens=pt, cached_tokens=ct, cached_share=round(ct / pt, 4) if pt else None)
    if pool:
        load = {}
        for lo in (0, 90, 100, 110):
            L = [r for r in deep if 100 * r["live_sum"] / pool >= lo]
            load[str(lo)] = dict(turns=len(L), cold=sum(1 for r in L if r["ttft_s"] >= 4.0),
                                 cold_wait_s=round(sum(r["ttft_s"] for r in L if r["ttft_s"] >= 4.0), 1))
        summary["pool"] = pool; summary["by_live_prompt_share_of_pool"] = load
    json.dump(dict(summary=summary, rows=rows), open(a.out, "w"))
    print(json.dumps({k: v for k, v in summary.items() if k != "trace"}), flush=True)
    return 0 if not summary["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
