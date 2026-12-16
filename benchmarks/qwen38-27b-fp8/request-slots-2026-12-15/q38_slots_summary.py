#!/usr/bin/env python3
"""q38_slots_summary.py <job output dir> <summary.json>: one record per boot of the qwen38 request-slot job."""
import json, os, re, sys

fo, out = sys.argv[1], sys.argv[2]
arms = ["n1-a", "n3-a", "n3c-a", "n2-a", "n4-a", "n3c-b", "n3-b"]
rows = []
for arm in arms:
    tag = f"qwen38-{arm}"
    log = open(os.path.join(fo, f"{tag}.server.log"), "rb").read().decode("utf-8", "replace")
    rec = {"boot": arm, "request_slots": int(re.match(r"n(\d)", arm).group(1)),
           "level3_state_cost": arm.startswith("n3c"),
           "token_pool": int(re.search(r"max_total_num_tokens=(\d+)", log).group(1)),
           "state_slots": int(re.search(r"max_mamba_cache_size: (\d+)", log).group(1)),
           "capped_warnings": log.count("is capped to"),
           "gpu_faults": len(re.findall(r"GPU Hang|HW Exception|Memory access fault", log)),
           "tracebacks": log.count("Traceback")}
    m = re.search(r"(\d+)/(\d+) passed", open(os.path.join(fo, f"{tag}-cap.log")).read())
    rec["capabilities"] = f"{m.group(1)}/{m.group(2)}" if m else None
    dec = json.load(open(os.path.join(fo, f"{tag}-decode.json")))
    rec["decode_one_request"] = [{"input_tokens": p["input_len"], "median_tok_s": round(p["median_tps"], 2),
                                  "runs_tok_s": p["runs_tps"], "runs_text_sha": p["runs_text_sha"]} for p in dec["points"]]
    for kind in ("smoke", "off"):
        p = os.path.join(fo, f"{tag}-{kind}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        rec[f"replay_{kind}"] = d["summary"]
        if kind == "off":
            turns = [r for r in d["rows"] if "prompt_tokens" in r]
            rec["replay_off_max_live_prompt_tokens"] = max(r["live_sum"] for r in turns)
            rec["replay_off_cold_turns_after_first"] = [
                {"session": r["session"], "turn": r["turn"], "prompt_tokens": r["prompt_tokens"],
                 "cached_tokens": r["cached_tokens"], "first_token_s": r["ttft_s"], "live_prompt_tokens": r["live_sum"]}
                for r in turns if r["turn"] > 0 and r["prompt_tokens"] - r["cached_tokens"] > 4096]
    rows.append(rec)
json.dump({"job": "5600-issue69-qwen38-sessions.sh", "preset": "qwen38 (DSpark default)", "boot_order": arms,
           "trace": "q38-off-3x2.json: six recorded agent sessions, three at a time, token counts and waits as recorded",
           "boots": rows}, open(out, "w"), indent=1)
print("wrote", out, len(rows))
