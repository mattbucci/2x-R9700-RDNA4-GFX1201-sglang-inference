#!/usr/bin/env python3
"""Paired comparison of hard-set cells. usage: hard_compare.py <runs dir> <hard-set.json> <base cell> <cell> [<cell> ...] [--json out.json]
A cell is a run directory name without the `qwen4-omp-` prefix. Per cell: resolved, sessions that ended at the wall
(elapsed >= 1,790 s), empty patches, median session seconds. Against the base cell: instances only the base resolves,
only the cell resolves, and the exact two-sided sign test on those; the same split for the instances where the base
ended at the wall."""
import glob, json, math, os, re, statistics as st, sys
argv = sys.argv[1:]; outj = None
if "--json" in argv:
    i = argv.index("--json"); outj = argv[i + 1]; del argv[i:i + 2]
runs, hard, base, cells = argv[0], json.load(open(argv[1]))["hard"], argv[2], argv[3:]
def jl(p):
    for line in open(p, errors="replace"):
        try: yield json.loads(line)
        except ValueError: pass
def cell(name):
    d = f"{runs}/qwen4-omp-{name}"
    res = {s["instance_id"]: bool(s.get("resolved")) for s in jl(d + "/scores.jsonl")} if os.path.exists(d + "/scores.jsonl") else {}
    el, patch = {}, {}
    for lf in glob.glob(d + "/logs/*.log"):
        m = re.search(r"# elapsed ([\d.]+)s", open(lf, errors="replace").read())
        if m: el[os.path.basename(lf)[:-4]] = float(m.group(1))
    for f in glob.glob(d + "/predictions.*_*.jsonl"):
        for p in jl(f): patch[p["instance_id"]] = bool((p.get("model_patch") or "").strip())
    return dict(res=res, el=el, patch=patch)
def sign_p(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
data = {c: cell(c) for c in [base] + cells}; out = {}
B = data[base]
print(f"{'cell':34s} {'scored':>6s} {'resolved':>8s} {'at wall':>7s} {'empty':>5s} {'med s':>6s} | vs {base}: base only / cell only (sign test p) | where the base ended at the wall")
for c in [base] + cells:
    D = data[c]; ids = [i for i in hard if i in D["res"]]
    r = sum(D["res"][i] for i in ids); wall = sum(D["el"].get(i, 0) >= 1790 for i in ids); empty = sum(not D["patch"].get(i, False) for i in ids)
    med = st.median(D["el"][i] for i in ids if i in D["el"]) if any(i in D["el"] for i in ids) else float("nan")
    row = dict(scored=len(ids), resolved=r, wall=wall, empty=empty, median_s=med); pair = ""
    if c != base:
        common = [i for i in ids if i in B["res"]]
        b = sum(B["res"][i] and not D["res"][i] for i in common); k = sum(D["res"][i] and not B["res"][i] for i in common)
        bw = [i for i in common if B["el"].get(i, 0) >= 1790]
        row.update(common=len(common), base_only=b, cell_only=k, p=round(sign_p(b, k), 4), base_wall=len(bw), base_wall_base_resolved=sum(B["res"][i] for i in bw),
                   base_wall_cell_resolved=sum(D["res"][i] for i in bw), base_wall_cell_wall=sum(D["el"].get(i, 0) >= 1790 for i in bw),
                   base_resolved_on_common=sum(B["res"][i] for i in common))
        pair = (f"{b} / {k} (p {row['p']:.3f}) over {len(common)}, base {row['base_resolved_on_common']} | {len(bw)} instances: base resolved {row['base_wall_base_resolved']}, "
                f"cell resolved {row['base_wall_cell_resolved']}, cell still at the wall {row['base_wall_cell_wall']}")
    out[c] = row
    print(f"{c:34s} {len(ids):6d} {r:8d} {wall:7d} {empty:5d} {med:6.0f} | {pair}")
if outj: json.dump(out, open(outj, "w"), indent=1)
