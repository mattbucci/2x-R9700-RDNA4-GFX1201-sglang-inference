#!/usr/bin/env python3
"""prof_parse.py <trace dir> <tokens>: per-token GPU kernel time and launch counts from torch profiler traces (one rank)."""
import collections, glob, gzip, json, sys
d, ntok = sys.argv[1], max(1, int(sys.argv[2]))
files = sorted(glob.glob(d + "/*.trace.json*"))
print("traces:", len(files))
for f in files[:1]:
    op = gzip.open if f.endswith(".gz") else open
    with op(f, "rt", errors="replace") as fh:
        ev = json.load(fh).get("traceEvents", [])
    kd, kc, cd, cc = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    for e in ev:
        if e.get("ph") != "X":
            continue
        cat = (e.get("cat") or "").lower()
        if cat == "kernel":
            kd[e.get("name", "?")] += e.get("dur", 0); kc[e.get("name", "?")] += 1
        elif cat == "cpu_op":
            cd[e.get("name", "?")] += e.get("dur", 0); cc[e.get("name", "?")] += 1
        elif cat == "python_function" or cat == "user_annotation":
            cd["[ann] " + e.get("name", "?")] += e.get("dur", 0); cc["[ann] " + e.get("name", "?")] += 1
    tot = sum(kd.values())
    print(f"GPU kernels: {tot/1000/ntok:.2f} ms/token, {sum(kc.values())/ntok:.0f} launches/token ({len(kd)} distinct)")
    for k, v in kd.most_common(28):
        print(f"  {v/1000/ntok:7.3f} ms/tok  {kc[k]/ntok:7.1f} x  {v/max(kc[k],1):7.1f} us  {k[:90]}")
    print(f"cpu ops: {sum(cc.values())/ntok:.0f} /token")
    for k, v in cd.most_common(22):
        print(f"  {v/1000/ntok:7.3f} ms/tok  {cc[k]/ntok:7.1f} x  {k[:90]}")
