"""Instances Qwen4 commonly fails with thinking on, from the scored 300-instance omp lanes.
usage: hard_set.py <runs dir> <out.json>"""
import glob, json, os, re, sys, collections
runs, outp = sys.argv[1], sys.argv[2]
def jl(p):
    for line in open(p, errors="replace"):
        try: yield json.loads(line)
        except ValueError: pass
def cell(name):
    d = f"{runs}/{name}"; res = {s["instance_id"]: bool(s.get("resolved")) for s in jl(d + "/scores.jsonl")}
    wall = {}; patch = {}
    for lf in glob.glob(d + "/logs/*.log"):
        el = re.search(r"# elapsed ([\d.]+)s", open(lf, errors="replace").read())
        if el: wall[os.path.basename(lf)[:-4]] = float(el.group(1)) >= 1790
    for f in glob.glob(d + "/predictions.*_*.jsonl"):
        for p in jl(f): patch[p["instance_id"]] = bool((p.get("model_patch") or "").strip())
    return res, wall, patch
T1, W1, P1 = cell("qwen4-omp-v5"); T2, W2, P2 = cell("qwen4-omp-v5-mtp"); O, WO, PO = cell("qwen4-omp-v5-mtp-thinkoff-s4")
others = {n: cell(n)[0] for n in ("flint-omp-v5-dflash-editorder", "inkling2-omp-v5", "qwen38-omp-v5", "qwen38-omp-v5-qwopus")}
ids = sorted(T2)
rows = []
for i in ids:
    rows.append(dict(id=i, t1=T1.get(i), t2=T2.get(i), off=O.get(i), w1=W1.get(i, False), w2=W2.get(i, False), p1=P1.get(i, False), p2=P2.get(i, False),
                     others=sum(bool(o.get(i)) for o in others.values())))
c = collections.Counter()
for r in rows:
    k = ("fail both thinking" if not r["t1"] and not r["t2"] else "fail one thinking" if not (r["t1"] and r["t2"]) else "pass both")
    c[k] += 1
    if k == "fail both thinking":
        c["  wall in both"] += r["w1"] and r["w2"]; c["  wall in one"] += (r["w1"] != r["w2"]); c["  wall in neither"] += not (r["w1"] or r["w2"])
        c["  solved by thinking off"] += bool(r["off"]); c["  solved by another model (any of 4)"] += r["others"] > 0
        c["  solved by off or another"] += bool(r["off"]) or r["others"] > 0
        c["  solved by nobody"] += not (bool(r["off"]) or r["others"] > 0)
        c["  wall in >=1 and solvable"] += (r["w1"] or r["w2"]) and (bool(r["off"]) or r["others"] > 0)
    if k == "fail one thinking":
        c["  (one) wall in the failing lane"] += (not r["t1"] and r["w1"]) or (not r["t2"] and r["w2"])
for k, v in c.items(): print(f"{k:42s} {v}")
wall_any = [r for r in rows if r["w1"] or r["w2"]]
print("wall in either thinking lane:", len(wall_any), "| resolved t1", sum(bool(r["t1"]) for r in wall_any), "t2", sum(bool(r["t2"]) for r in wall_any), "off", sum(bool(r["off"]) for r in wall_any))
# hard set: thinking failed in at least one lane by stalling (wall) or failed in both, and somebody solves it
hard = [r for r in rows if (r["off"] or r["others"] > 0) and ((not r["t1"] and not r["t2"]) or (not r["t1"] and r["w1"]) or (not r["t2"] and r["w2"]))]
print("hard set (solvable; thinking failed both, or failed at the wall in one):", len(hard), "| t1", sum(bool(r["t1"]) for r in hard), "t2", sum(bool(r["t2"]) for r in hard), "off", sum(bool(r["off"]) for r in hard),
      "| wall t1", sum(r["w1"] for r in hard), "t2", sum(r["w2"] for r in hard), "| repos", dict(collections.Counter(r["id"].rsplit("-", 1)[0].split("__")[0] for r in hard)))
json.dump(dict(rows=rows, hard=[r["id"] for r in hard]), open(outp, "w"), indent=1)
