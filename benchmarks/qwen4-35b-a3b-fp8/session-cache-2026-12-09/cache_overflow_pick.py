#!/usr/bin/env python3
"""Pick the cache flags from the overflow arms of the Qwen4 session-cache A/B.

    cache_overflow_pick.py <out dir> <logs root>

Arms (one boot each, all with 32 state slots, a workload whose six contexts outgrow the pool): o32 (default
eviction and checkpoints), o32l3 (checkpoint level 3), o32c3 (level 3 with cost-based state eviction). The simplest
flags win unless a richer arm finished every turn without errors, answered within 2 of o32 and took at most
MAX_RATIO of o32's summed session wall time; of two richer arms within 3 % of each other the simpler one wins.
Writes overflow-summary.json and rewrites `chosen` and `chosen-args` (the earlier choice is kept as chosen-args.fit).
"""
import json, os, re, shutil, sys

MAX_RATIO = 0.90
out, logs = sys.argv[1], sys.argv[2]
arms = {}
for name in ("o32", "o32l3", "o32c3"):
    a = {"flags": open(os.path.join(out, f"args-{name}")).read().strip()}
    try:
        s = json.load(open(os.path.join(out, f"{name}.json")))["summary"]
        a.update({k: s.get(k) for k in ("session_wall_s_sum", "ttft_s_sum", "ttft_s_p90", "ttft_s_max", "cold_turns",
                                         "cached_share", "final_prompt_tokens", "correct", "asked", "errors", "turns_done")})
        a["complete"] = s.get("errors") == 0 and s.get("turns_done") == s.get("sessions", 0) * s.get("turns", 0)
    except (OSError, ValueError, KeyError):
        a["complete"] = False
    try:
        data = open(os.path.join(logs, f"cachepress-{name}", "server.log"), "rb").read()
        m = re.search(rb"max_total_num_tokens=(\d+)", data)
        a["pool_tokens"] = int(m.group(1)) if m else None
        a["prefill_new_tokens"] = sum(int(n) for n in re.findall(rb"TP0[^\]]*\] Prefill batch, #new-seq: \d+, #new-token: (\d+)", data))
    except OSError:
        pass
    arms[name] = a
    print(name, json.dumps(a))
base = arms["o32"]
chosen, why = "o32", "no richer arm qualified"
if base.get("complete"):
    ok = [n for n in ("o32l3", "o32c3")
          if arms[n].get("complete") and arms[n]["correct"] >= base["correct"] - 2
          and arms[n]["session_wall_s_sum"] <= MAX_RATIO * base["session_wall_s_sum"]]
    if ok:
        best = min(ok, key=lambda n: arms[n]["session_wall_s_sum"])
        if best == "o32c3" and "o32l3" in ok and arms["o32l3"]["session_wall_s_sum"] <= 1.03 * arms["o32c3"]["session_wall_s_sum"]:
            best = "o32l3"
        chosen = best
        why = f"{best} took {arms[best]['session_wall_s_sum'] / base['session_wall_s_sum']:.3f} of o32's session time"
else:
    why = "o32 did not finish cleanly: the flags of the first A/B's simplest winning arm stay"
flags = arms[chosen]["flags"]
prev = os.path.join(out, "chosen-args")
if os.path.isfile(prev) and not os.path.isfile(prev + ".fit"):
    shutil.copy(prev, prev + ".fit")
json.dump({"what": "Qwen4 session cache: six sessions whose contexts outgrow the 425K pool, 32 state slots in every arm",
           "arms": arms, "chosen": chosen, "why": why}, open(os.path.join(out, "overflow-summary.json"), "w"), indent=1)
for name, text in (("chosen", chosen), ("chosen-args", flags)):
    tmp = os.path.join(out, "." + name + ".new")
    open(tmp, "w").write(text + "\n")
    os.replace(tmp, os.path.join(out, name))
print(f"chosen: {chosen} ({why}); flags: {flags}")
