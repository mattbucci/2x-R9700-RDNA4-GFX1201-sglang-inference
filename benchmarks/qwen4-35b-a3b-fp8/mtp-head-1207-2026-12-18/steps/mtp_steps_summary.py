#!/usr/bin/env python3
"""Summarize the Qwen4 MTP draft-step A/B and choose the step count for the lanes that follow.

    mtp_steps_summary.py <out dir> <arm>...        arm names are s<steps>-<round>, e.g. s3-a s2-a s1-a s1-b s2-b s3-b

Reads <arm>-sweep.json (decode_ab), <arm>-replay.json (turn_replay) and <arm>-conc{1,2}.json (concurrent_decode).
Writes summary.json and `chosen`: the step count with the highest mean replay rate (completion tokens over request
seconds, 6 concurrent agent streams), if it beats 3 steps in every round and by at least MIN_GAIN on the mean, and
its replays had no errors; otherwise 3, the count the 36-instance SWE-bench cell was scored with.
"""
import json, os, statistics as st, sys

MIN_GAIN = 1.03
out, arms = sys.argv[1], sys.argv[2:]


def load(name):
    try:
        with open(os.path.join(out, name)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


doc = {"what": "Qwen4-35B-A3B FP8, MTP draft at 1, 2 or 3 draft steps; one boot per arm, rounds a and b in opposite "
               "orders; replay = 48 recorded agent turns on 6 concurrent streams", "arms": {}}
for arm in arms:
    steps, rnd = int(arm[1]), arm.split("-", 1)[1]
    a = {"steps": steps, "round": rnd}
    sw = load(f"{arm}-sweep.json")
    if sw:
        a["single_stream"] = [
            {"input_tokens": p["input_len"], "tok_s": round(p["median_tps"], 1),
             "cycle_ms": (lambda g: round(st.median(g), 2) if g else None)([x for x in p["runs_median_gap_ms"] if x is not None]),
             "tokens_per_cycle": round(sum(p["runs_completion_tokens"]) / max(1, sum(p["runs_verify_ct"])), 2)}
            for p in sw["points"]]
    rp = load(f"{arm}-replay.json")
    if rp:
        rows = rp["rows"]
        ok = [r for r in rows if r.get("completion_tokens") and not r.get("error")]
        tok, sec = sum(r["completion_tokens"] for r in ok), sum(r["seconds"] for r in ok)
        a["replay"] = {"turns": len(ok), "errors": len(rows) - len(ok), "tokens": tok,
                       "request_seconds": round(sec, 1), "tok_s_per_stream": round(tok / sec, 2) if sec else None,
                       "wall_seconds": rp.get("seconds"),
                       "tok_s_total": round(tok / rp["seconds"], 1) if rp.get("seconds") else None,
                       "length_finishes": sum(r.get("finish_reason") == "length" for r in ok),
                       "tool_turns": sum(bool(r.get("tools")) for r in ok)}
    conc = [c for c in (load(f"{arm}-conc1.json"), load(f"{arm}-conc2.json")) if c]
    if conc:
        levels = sorted({r["requests"] for c in conc for r in c["rows"]})
        a["per_request_by_requests"] = {
            str(n): [r["per_request"] for c in conc for r in c["rows"] if r["requests"] == n] for n in levels}
    doc["arms"][arm] = a
    print(arm, json.dumps({k: v for k, v in a.items() if k not in ("steps", "round")}))

rate = {}
for arm, a in doc["arms"].items():
    r = (a.get("replay") or {}).get("tok_s_per_stream")
    if r and not a["replay"]["errors"] and a["replay"]["turns"] >= 40:
        rate.setdefault(a["steps"], {})[a["round"]] = r
chosen, why = 3, "default"
base = rate.get(3, {})
if len(base) >= 2:
    best = None
    for s, by in rate.items():
        if s == 3 or set(by) != set(base):
            continue
        if all(by[r] > base[r] for r in base) and st.mean(by.values()) >= MIN_GAIN * st.mean(base.values()):
            if best is None or st.mean(by.values()) > st.mean(rate[best].values()):
                best = s
    if best is not None:
        chosen = best
        why = (f"{best} steps: {st.mean(rate[best].values()):.1f} tok/s per stream against "
               f"{st.mean(base.values()):.1f} at 3 steps, ahead in every round")
    else:
        why = "no step count beat 3 steps in every round by the margin"
else:
    why = "3-step replay missing or failed in a round"
doc["replay_tok_s_per_stream"] = {str(s): by for s, by in sorted(rate.items())}
doc["chosen_steps"], doc["chosen_reason"] = chosen, why
with open(os.path.join(out, "summary.json"), "w") as f:
    json.dump(doc, f, indent=1)
with open(os.path.join(out, "chosen.tmp"), "w") as f:
    f.write(f"{chosen}\n")
os.replace(os.path.join(out, "chosen.tmp"), os.path.join(out, "chosen"))
print("replay tok/s per stream by steps and round:", doc["replay_tok_s_per_stream"])
print(f"chosen {chosen}: {why}")
