#!/usr/bin/env python3
"""Issue 62 summary: slow decode cells per preset under GPU_MAX_HW_QUEUES 8 and 4.
usage: hwq_summary.py <out dir> <summary.json> [--slow 0.85]
A cell is one (boot, pass, request count). Its reference is the best rate any boot of the preset reached at that
request count; a cell under --slow times the reference is slow (on Qwen4 the slow state costs about 20 ms a step)."""
import glob, json, os, re, sys, collections
d, outp = sys.argv[1:3]; slow = float(sys.argv[sys.argv.index("--slow") + 1]) if "--slow" in sys.argv else 0.85
cells = collections.defaultdict(list)                      # preset -> [(queues, boot, pass, n, tok_s)]
for f in sorted(glob.glob(d + "/*-q[0-9]*-b[0-9]*-[0-9].json")):
    m = re.match(r"(.+)-q(\d+)-b(\d+)-(\d)\.json$", os.path.basename(f))
    try: rows = json.load(open(f))["rows"]
    except (OSError, ValueError, KeyError): continue
    for r in rows: cells[m.group(1)].append((int(m.group(2)), int(m.group(3)), int(m.group(4)), r["requests"], r["tok_per_s"]))
res = {}
for preset, C in cells.items():
    ref = {}
    for q, b, p, n, v in C: ref[n] = max(ref.get(n, 0), v)
    print(f"\n== {preset}: best rate per request count {dict(sorted(ref.items()))}")
    res[preset] = dict(reference=ref, arms={}, boots=[])
    for b in sorted({c[1] for c in C}):
        B = [c for c in C if c[1] == b]; q = B[0][0]
        line = []
        for n in sorted(ref):
            v = [c[4] for c in sorted(B, key=lambda c: c[2]) if c[3] == n]
            line.append(f"n={n}: " + "/".join(("*" if x < slow * ref[n] else "") + f"{x:.0f}" for x in v))
        ns = sum(c[4] < slow * ref[c[3]] for c in B)
        res[preset]["boots"].append(dict(boot=b, queues=q, cells=len(B), slow=ns, slow_at=sorted({c[3] for c in B if c[4] < slow * ref[c[3]]})))
        print(f"  boot {b} queues {q}: slow {ns} of {len(B)} | " + "  ".join(line))
    for q in sorted({c[0] for c in C}):
        A = [c for c in C if c[0] == q]; ns = sum(c[4] < slow * ref[c[3]] for c in A)
        boots = sorted({c[1] for c in A}); sb = sum(1 for b in boots if any(c[1] == b and c[4] < slow * ref[c[3]] for c in A))
        res[preset]["arms"][str(q)] = dict(boots=len(boots), boots_with_a_slow_cell=sb, cells=len(A), slow_cells=ns)
        print(f"  queues {q}: {ns} of {len(A)} cells slow, {sb} of {len(boots)} boots with a slow cell")
json.dump(res, open(outp, "w"), indent=1)
