#!/usr/bin/env python3
"""Collect LoopCD SWE-bench tuning batches into one receipts JSON."""
import json, re, glob, os, sys
runs, out = sys.argv[1], sys.argv[2]
arms = ["stock", "s025", "s050", "s100", "g050", "h025", "hg025", "f025", "a050"]
env = {"stock": "INKLING_LOOPCD=0", "s025": "strength 0.25", "s050": "strength 0.5 (production)",
       "s100": "strength 1.0", "g050": "strength 0.5 + GUIDE_THINKING=1",
       "h025": "hidden mode, strength 0.25 (patch 153)", "hg025": "hidden mode 0.25 + GUIDE_THINKING=1",
       "f025": "logit mode, fixed strength 0.25 (ADAPTIVE=0)", "a050": "logit mode 0.5 + plausibility cutoff 0.1"}
batches = []; tot = {a: [0, 0, 0.0] for a in arms}
b = 1
while os.path.exists(f"{runs}/inkling2-omp-lcd-stock-b{b}/scores.jsonl"):
    rec = {"batch": b, "arms": {}}
    ok = True
    for a in arms:
        d = f"{runs}/inkling2-omp-lcd-{a}-b{b}"
        if not os.path.exists(d + "/scores.jsonl"): continue
        sc = {json.loads(l)["instance_id"]: json.loads(l) for l in open(d + "/scores.jsonl")}
        pr = [json.loads(l) for l in open(d + "/predictions.jsonl")]
        el = []; per = {}
        for f in sorted(glob.glob(f"/data/logs/lcd-swe/b{b}/{a}-rollout-*.log")):
            for iid, x in re.findall(r"^\[\d+/\d+\] (\S+) .*?\n(?:.*\n)*?  done rc=\S+ elapsed=([\d.]+)s", open(f, errors="replace").read(), re.M):
                per[iid] = float(x)
        el = list(per.values())
        rec["arms"][a] = {"resolved": sorted(i for i, s in sc.items() if s.get("resolved")),
                          "n": len(pr), "nonempty": sum(1 for p in pr if p.get("model_patch")),
                          "wall_s_sum": round(sum(el)), "wall_s_median": sorted(el)[len(el) // 2] if el else None, "wall_s": per}
        rec["ids"] = sorted(p["instance_id"] for p in pr)
    if not ok: break
    for a in rec["arms"]:
        tot[a][0] += len(rec["arms"][a]["resolved"]); tot[a][1] += rec["arms"][a]["n"]; tot[a][2] += rec["arms"][a]["wall_s_sum"]
    batches.append(rec); b += 1
doc = {"what": "LoopCD settings on SWE-bench Lite, paired batches of 12 (7 stock-resolved + 5 stock-unresolved in the omp v5 lane)",
       "method": "launch.sh inkling2 with production flags (DSpark, 32 slots, lazy off), 3 shards, omp scaffold, --docker --neutral-cues, timeout 1800 s, docker scorer; arm order rotates per batch; the patch 153 arms (h025 hg025 f025 a050) of batches 1 and 2 ran later than their stock arm, on the same instances; batch 2 stock and patch 153 arms and every later batch ran with the 12 GiB container cap; s050 batch 3 resumed from a partial run, so its wall_s covers only the resumed sessions; batch 3 was scored after a DNS failure at the first attempt",
       "arms": env, "batches": batches,
       "totals": {a: {"resolved": t[0], "n": t[1], "wall_s_sum": round(t[2])} for a, t in tot.items()}}
tmp = out + ".tmp"; json.dump(doc, open(tmp, "w"), indent=1); os.replace(tmp, out)
for a in arms: print(a, *tot[a])
