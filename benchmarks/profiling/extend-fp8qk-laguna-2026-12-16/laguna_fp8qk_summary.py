#!/usr/bin/env python3
"""Summarise the laguna fp8 QK gate (job 5700) and needle controls (job 5810).
usage: laguna_fp8qk_summary.py <gate dir> <controls dir> <gate needle default json> <gate needle fp8qk json> <out.json>"""
import json, sys, glob, os
gate, ctl, n0, n1, out = sys.argv[1:6]
arms = {"0": "bf16_upcast_qk", "1": "fp8_qk"}
def cells(path):
    d = json.load(open(path))
    return [{"input_tokens": r["actual_prompt_tokens"], "target": r["context"], "depth": r["depth"],
             "found": bool(r["found"]), "completion_tokens": r["completion_tokens"],
             "finish_reason": r["finish_reason"], "seconds": r["seconds"],
             "content_tail": r.get("content_tail", "")[-80:]} for r in d["results"]]
S = {"preset": "laguna", "switch": "SGLANG_EXTEND_FP8_QK (0 = bf16-upcast QK, the preset as shipped; 1 = fp8 QK dot)",
     "gate_boot_order": "0 1 1 0", "control_boot_order": "1 0 0 1", "arms": {}}
for q, name in arms.items():
    A = {"cold_prefill": [], "cache_hit_turn_ms": [], "decode_tok_s": [], "capabilities": [], "reasoning_probe": None}
    for b in "ab":
        t = f"laguna-qk{q}-{b}"
        p = json.load(open(f"{gate}/{t}-prefill.json"))
        A["cold_prefill"].append({"boot": b, "rows": [{"input_tokens": r["input_len"], "median_s": r["median_s"],
                                                      "tok_per_s": r["prefill_tok_per_s"]} for r in p["rows"]]})
        w = json.load(open(f"{gate}/{t}-warm.json"))
        A["cache_hit_turn_ms"].append({"boot": b, "rows": [{"prompt_tokens": e["actual_prompt_tokens"],
            "new_tokens": e["suffix_tokens_requested"], "median_ttft_ms": e["median_ttft_ms"]}
            for r in w["results"] for e in r["extend_rows"]]})
        d = json.load(open(f"{gate}/{t}-decode.json"))
        A["decode_tok_s"].append({"boot": b, "points": [{"input_tokens": x["input_len"], "median_tps": round(x["median_tps"], 2),
            "text_sha": sorted(set(x["runs_text_sha"]))} for x in d["points"]]})
        for line in open(f"{gate}/{t}-cap.log", errors="replace"):
            if "passed in" in line:
                A["capabilities"].append({"boot": b, "result": line.strip().strip("- ").split(" in ")[0]})
        qf = f"{gate}/{t}-quality256k.json"
        if os.path.exists(qf):
            qd = json.load(open(qf))
            A["reasoning_probe"] = {"boot": b, "overall": qd["overall"],
                                    "by_length": [{"tokens": r["actual_tokens"], "score": r["score"]} for r in qd["results"]]}
    g = cells(n0 if q == "0" else n1)
    A["needle_gate"] = {"found": sum(c["found"] for c in g), "cells": len(g), "rows": g}
    cb = {b: cells(f"{ctl}/laguna-qk{q}-{b}-needle.json") for b in "ab"}
    same = [(x["found"], x["completion_tokens"], x["finish_reason"], x["content_tail"]) for x in cb["a"]] == \
           [(x["found"], x["completion_tokens"], x["finish_reason"], x["content_tail"]) for x in cb["b"]]
    A["needle_control"] = {"found_per_boot": [sum(c["found"] for c in cb[b]) for b in "ab"], "cells": len(cb["a"]),
                           "boots_identical_cell_by_cell": same, "rows_boot_a": cb["a"], "rows_boot_b_seconds": [c["seconds"] for c in cb["b"]]}
    S["arms"][name] = A
u, f = S["arms"]["bf16_upcast_qk"]["needle_control"]["rows_boot_a"], S["arms"]["fp8_qk"]["needle_control"]["rows_boot_a"]
S["needle_control_diff"] = {
    "lost_under_fp8_qk": [f"{a['input_tokens']}@{a['depth']}" for a, b in zip(u, f) if a["found"] and not b["found"]],
    "gained_under_fp8_qk": [f"{a['input_tokens']}@{a['depth']}" for a, b in zip(u, f) if b["found"] and not a["found"]],
    "missed_on_both": [f"{a['input_tokens']}@{a['depth']}" for a, b in zip(u, f) if not a["found"] and not b["found"]]}
S["disposition"] = "laguna keeps the bf16-upcast QK; SGLANG_EXTEND_FP8_QK=1 remains a per-launch opt-in"
json.dump(S, open(out, "w"), indent=1)
print(json.dumps({k: S[k] for k in ("needle_control_diff", "disposition")}, indent=1))
for name, A in S["arms"].items():
    print(name, "control", A["needle_control"]["found_per_boot"], "identical", A["needle_control"]["boots_identical_cell_by_cell"],
          "gate", A["needle_gate"]["found"], "/", A["needle_gate"]["cells"], "caps", [c["result"] for c in A["capabilities"]],
          "probe", A["reasoning_probe"] and A["reasoning_probe"]["overall"])
    for bp in A["cold_prefill"]: print("  prefill", bp["boot"], [(r["input_tokens"], r["median_s"], r["tok_per_s"]) for r in bp["rows"]])
    for bp in A["cache_hit_turn_ms"]: print("  hit", bp["boot"], [(r["prompt_tokens"], r["new_tokens"], r["median_ttft_ms"]) for r in bp["rows"]])
    for bp in A["decode_tok_s"]: print("  decode", bp["boot"], [(r["input_tokens"], r["median_tps"], r["text_sha"]) for r in bp["points"]])
