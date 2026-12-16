#!/usr/bin/env python3
"""Summarise the Qwen3.6 pool record (job 5900). usage: q36_pool_summary.py <job out dir> <summary.json>"""
import json, re, sys, os
d, out = sys.argv[1], sys.argv[2]
log = open(os.path.join(d, "driver.log"), errors="replace").read()
S = {"note": "FP8 builds; state slots = 5 per request slot + 2 for the n arms; sizes are per card", "presets": {}}
for preset in ("qwen36-27b", "qwen36-moe"):
    rows = []
    for arm in ("ship", "n1", "n2", "n4"):
        tag = f"{preset}-{arm}"
        g = lambda pat: (re.search(re.escape(tag) + pat, log) or [None, None])[1]
        r = {"arm": arm, "request_slots_asked": {"ship": 8, "n1": 1, "n2": 2, "n4": 4}[arm],
             "capped_to": (lambda m: int(m) if m else None)(g(r" pool \d+ tokens \| max_running_requests is capped to (\d+)")),
             "state_slots": int(g(r" Mamba Cache is allocated\. max_mamba_cache_size: (\d+)")),
             "state_cache_gb": float(g(r" Mamba Cache is allocated\..*?ssm_state size: ([\d.]+)GB")),
             "token_pool": int(g(r" pool (\d+) tokens")),
             "kv_k_gb": float(g(r" KV Cache is allocated\..*?K size: ([\d.]+) GB")),
             "kv_v_gb": float(g(r" KV Cache is allocated\..*?V size: ([\d.]+) GB")),
             "avail_after_pools_gb": float(g(r" KV Cache is allocated\..*?avail mem=([\d.]+) GB")),
             "capabilities": g(r" caps rc=0: --- (\d/\d passed)"),
             "faults": int(g(r" server log: faults (\d+)"))}
        dj = json.load(open(os.path.join(d, tag + "-decode.json")))
        r["decode"] = [{"input_tokens": p["input_len"], "median_tps": round(p["median_tps"], 2), "text_sha": sorted(set(p["runs_text_sha"]))} for p in dj["points"]]
        rows.append(r)
    per_slot = (rows[1]["token_pool"] - rows[3]["token_pool"]) / (rows[3]["state_slots"] - rows[1]["state_slots"])
    S["presets"][preset] = {"rows": rows, "tokens_per_state_slot": round(per_slot), "tokens_per_request_slot": round(5 * per_slot)}
json.dump(S, open(out, "w"), indent=1)
for p, v in S["presets"].items():
    print(p, "tokens per state slot", v["tokens_per_state_slot"], "per request slot", v["tokens_per_request_slot"])
    for r in v["rows"]:
        print("  ", r["arm"], "cap", r["capped_to"], "state", r["state_slots"], r["state_cache_gb"], "GB | pool", r["token_pool"], "| KV", r["kv_k_gb"], "+", r["kv_v_gb"], "| avail", r["avail_after_pools_gb"], "|", r["capabilities"], "| decode", [(x["input_tokens"], x["median_tps"]) for x in r["decode"]], "| sha", [x["text_sha"][0][:6] for x in r["decode"]])
