#!/usr/bin/env python3
"""Summarize the Qwen4 session-cache A/B (sessions_pressure.py arms) and choose the cache flags for later boots.

    cache_pressure_summary.py pick  <out dir> <logs root> <arm>...
    cache_pressure_summary.py final <out dir> <logs root> <arm>...

Arm names are <variant>-<round>, e.g. base-a s32-a s32c-a. Per arm it reads <out dir>/<arm>.json (the driver),
<out dir>/<arm>-sweep.json (decode_ab, single stream) and <logs root>/cachepress-<arm>/server.log (pool size, state
slots, prefill volume). <out dir>/args-<variant> holds a variant's server flags.

pick  writes `best`: the variant other than base with the lowest summed session wall time among those that
      finished every turn without errors and answered within 2 of base. Empty when none qualifies.
final writes summary.json, `chosen` and `chosen-args`: the `best` variant if, in every round it ran, its summed
      session wall time and its cold turns are no higher than base's, its mean session wall time is at most
      MAX_RATIO of base's, its single-stream decode rate is at least MIN_DECODE of base's and it answered within
      2 of base; otherwise base (no extra flags).
"""
import json, os, re, statistics as st, sys

MAX_RATIO, MIN_DECODE = 0.90, 0.97
stage, out, logs, arms = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def server(arm):
    try:
        data = open(os.path.join(logs, f"cachepress-{arm}", "server.log"), "rb").read()
    except OSError:
        return {}
    o = {}
    m = re.search(rb"max_total_num_tokens=(\d+)", data)
    if m:
        o["pool_tokens"] = int(m.group(1))
    m = re.search(rb"max_mamba_cache_size: (\d+)", data)
    if m:
        o["state_slots"] = int(m.group(1))
    pre = [(int(s), int(n), int(c)) for s, n, c in
           re.findall(rb"TP0[^\]]*\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)", data)]
    o["prefill_new_tokens"] = sum(r[1] for r in pre)
    o["prefill_cached_tokens"] = sum(r[2] for r in pre)
    return o


doc = {"what": "Qwen4-35B-A3B FP8 with the MTP draft: concurrent long sessions (sessions_pressure.py) under "
               "different splits of cache memory between saved recurrent states and the token pool, and "
               "different checkpoint policies; one boot per arm", "arms": {}}
for arm in arms:
    variant, rnd = arm.rsplit("-", 1)
    a = {"variant": variant, "round": rnd, "flags": (open(os.path.join(out, f"args-{variant}")).read().strip()
                                                      if os.path.isfile(os.path.join(out, f"args-{variant}")) else None)}
    a.update(server(arm))
    d = load(os.path.join(out, f"{arm}.json"))
    if d:
        s = d["summary"]
        a.update({k: s.get(k) for k in ("sessions", "turns", "wall_s", "session_wall_s_sum", "errors", "turns_done",
                                         "ttft_s_sum", "ttft_s_p50", "ttft_s_p90", "ttft_s_max", "cold_turns",
                                         "cached_share", "final_prompt_tokens", "correct", "asked",
                                         "completion_tokens")})
        a["complete"] = (s.get("errors") == 0 and s.get("turns_done") == s.get("sessions", 0) * s.get("turns", 0))
    sw = load(os.path.join(out, f"{arm}-sweep.json"))
    if sw and sw.get("points"):
        a["single_stream_tok_s"] = [round(p["median_tps"], 1) for p in sw["points"]]
    doc["arms"][arm] = a

cols = ("pool_tokens", "state_slots", "session_wall_s_sum", "ttft_s_sum", "ttft_s_p90", "cold_turns", "cached_share",
        "prefill_new_tokens", "correct", "asked", "errors", "single_stream_tok_s")
print(f"{'arm':10} " + " ".join(f"{c[:14]:>14}" for c in cols))
for arm, a in doc["arms"].items():
    print(f"{arm:10} " + " ".join(f"{str(a.get(c)):>14}" for c in cols))


def rounds(variant):
    return {a["round"]: a for a in doc["arms"].values() if a["variant"] == variant}


base = rounds("base")


def answers_ok(a, b):
    return a.get("correct") is not None and b.get("correct") is not None and a["correct"] >= b["correct"] - 2


if stage == "pick":
    ref = base.get("a") or next(iter(base.values()), None)
    cands = [a for a in doc["arms"].values()
             if a["variant"] != "base" and a.get("complete") and ref and answers_ok(a, ref)]
    best = min(cands, key=lambda a: a["session_wall_s_sum"])["variant"] if cands else ""
    open(os.path.join(out, "best"), "w").write(best + "\n")
    print("best variant:", best or "(none qualifies)")
    sys.exit(0)

best = (open(os.path.join(out, "best")).read().strip() if os.path.isfile(os.path.join(out, "best")) else "")
chosen, why = "base", "no variant qualified in the first round"
if best:
    cand = rounds(best)
    shared = sorted(set(cand) & set(base))
    why = None
    if len(shared) < 2:
        why = f"{best} and base share only {len(shared)} round(s)"
    for r in shared:
        c, b = cand[r], base[r]
        if why:
            break
        if not (c.get("complete") and b.get("complete")):
            why = f"round {r}: an arm did not finish every turn without errors"
        elif c["session_wall_s_sum"] > b["session_wall_s_sum"]:
            why = f"round {r}: {best} took longer than base"
        elif c["cold_turns"] > b["cold_turns"]:
            why = f"round {r}: {best} had more cold turns than base"
        elif not answers_ok(c, b):
            why = f"round {r}: {best} answered {c['correct']} against base {b['correct']}"
    if not why:
        ratio = st.mean(cand[r]["session_wall_s_sum"] for r in shared) / st.mean(base[r]["session_wall_s_sum"] for r in shared)
        dec = [(st.mean(x) if x else None) for x in
               ([a["single_stream_tok_s"][0] for a in (cand[r] for r in shared) if a.get("single_stream_tok_s")],
                [a["single_stream_tok_s"][0] for a in (base[r] for r in shared) if a.get("single_stream_tok_s")])]
        doc["decision_inputs"] = {"session_wall_ratio": round(ratio, 3), "single_stream_tok_s": dec}
        if ratio > MAX_RATIO:
            why = f"mean session wall ratio {ratio:.3f} is above {MAX_RATIO}"
        elif not (dec[0] and dec[1]):
            why = "a single-stream decode rate is missing"
        elif dec[0] < MIN_DECODE * dec[1]:
            why = f"single-stream decode {dec[0]:.1f} tok/s is under {MIN_DECODE} of base {dec[1]:.1f}"
        else:
            chosen, why = best, f"session wall ratio {ratio:.3f}, decode {dec[0]:.1f} against {dec[1]:.1f} tok/s"
doc["best"], doc["chosen"], doc["why"] = best, chosen, why
flags = ""
if chosen != "base":
    flags = open(os.path.join(out, f"args-{chosen}")).read().strip()
open(os.path.join(out, "chosen"), "w").write(chosen + "\n")
open(os.path.join(out, "chosen-args"), "w").write(flags + "\n")
json.dump(doc, open(os.path.join(out, "summary.json"), "w"), indent=1)
print(f"chosen: {chosen} ({why}); flags: {flags or '(none)'}")
