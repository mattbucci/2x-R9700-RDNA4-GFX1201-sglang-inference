"""Cold turns of one SWE-bench omp cell in 10-minute bins, with the sum of the live sessions' prompts.
usage: cold_bins.py <omp sessions store> <run dir> <pool tokens> [sessions since epoch [until epoch]]"""
import calendar, glob, json, os, re, sys, time
store, run, pool = sys.argv[1], sys.argv[2], int(sys.argv[3])
def ts(name):
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d)-(\d\d)-(\d\d)", name)
    return calendar.timegm(tuple(int(x) for x in m.groups()) + (0, 0, 0)) if m else None
# sessions of this lane: every session file that started after the run dir's first log
t0 = float(sys.argv[4]) if len(sys.argv) > 4 else min(os.path.getmtime(f) for f in glob.glob(run + "/logs/*.log")) - 1900
sess = []
for d in glob.glob(store + "/--work-repo-*--"):
    for f in glob.glob(d + "/*.jsonl"):
        t = ts(os.path.basename(f))
        if not t or t < t0 or (len(sys.argv) > 5 and t > float(sys.argv[5])):
            continue
        turns = []
        for line in open(f, errors="replace"):
            try:
                o = json.loads(line)
            except ValueError:
                continue
            mm = o.get("message") or {}
            if mm.get("role") != "assistant" or not mm.get("timestamp"):
                continue
            u = mm.get("usage") or {}
            turns.append((mm["timestamp"] / 1000, (u.get("input") or 0) + (u.get("cacheRead") or 0) + (u.get("output") or 0), (mm.get("ttft") or 0) / 1000))
        if turns:
            sess.append(turns)
start = min(s[0][0] for s in sess)
bins = {}
expo = {}
for s in sess:
    for t, p, ttft in s:
        b = int((t - start) // 600)
        live = sorted((max((x[1] for x in o if x[0] <= t), default=0) for o in sess if o[0][0] <= t <= o[-1][0] + 1), reverse=True)
        r = bins.setdefault(b, dict(turns=0, cold=0, wait=0.0, peak=0, top=[]))
        lv = 100 * sum(live) / pool; cz = ttft >= 4.0 and p >= 12000
        for lo in (0, 90, 100, 110):
            if lv >= lo:
                e = expo.setdefault(lo, [0, 0, 0.0]); e[0] += 1; e[1] += cz; e[2] += ttft if cz else 0
        r["turns"] += 1
        if ttft >= 4.0 and p >= 12000:
            r["cold"] += 1; r["wait"] += ttft
        if sum(live) > r["peak"]:
            r["peak"] = sum(live); r["top"] = live[:6]
print(f"sessions {len(sess)}, first turn {time.strftime('%H:%M:%S', time.localtime(start))}")
for b in sorted(bins):
    r = bins[b]
    print(f"min {10 * b:3d}-{10 * b + 10:3d}: {r['turns']:4d} turns, {r['cold']:3d} cold, wait {r['wait']:6.0f} s, peak live sum {r['peak']:6d} ({100 * r['peak'] / pool:3.0f} % of pool) "
          f"sessions at peak (K tok): {' '.join(str(x // 1000) for x in r['top'])}")
for lo in sorted(expo):
    e = expo[lo]
    print(f"turns arriving with live prompts at {lo:3d} % of the pool or more: {e[0]:5d}, cold {e[1]:4d} ({100 * e[1] / max(1, e[0]):5.1f} %), cold wait {e[2]:6.0f} s")
