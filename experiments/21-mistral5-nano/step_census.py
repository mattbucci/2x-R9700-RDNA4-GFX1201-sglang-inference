# One decode step of a Nano trace: kernels in launch order with min / median durations, per full kernel name.
# usage: python step_census.py <trace.json.gz> <step marker substring> [--seq N]
import gzip, json, statistics, sys, collections
path, marker = sys.argv[1], sys.argv[2]
seq = int(sys.argv[sys.argv.index('--seq') + 1]) if '--seq' in sys.argv else 0
with gzip.open(path, 'rt', errors='replace') as h:
    data = json.load(h)
ev = [e for e in data.get('traceEvents', []) if isinstance(e, dict) and e.get('ph') == 'X'
      and str(e.get('cat', '')).lower() == 'kernel' and e.get('dur', 0) > 0 and 'ts' in e]
ev.sort(key=lambda e: e['ts'])
steps, cur = [], []
for e in ev:
    cur.append(e)
    if marker in e['name']:
        steps.append(cur); cur = []
lens = collections.Counter(len(s) for s in steps)
mode = lens.most_common(1)[0][0]
full = [s for s in steps if len(s) == mode]
print(f'kernel events {len(ev)}, steps {len(steps)}, launches per step (mode) {mode} in {len(full)} steps; other lengths {sorted(lens)[:8]}')
if not full: sys.exit(0)
# wall span of a step and the union of kernel intervals inside it
spans, busy = [], []
for s in full:
    spans.append(s[-1]['ts'] + s[-1]['dur'] - s[0]['ts'])
    end, b = 0.0, 0.0
    for e in s:
        a, z = e['ts'], e['ts'] + e['dur']
        if z > end: b += z - max(a, end); end = z
    busy.append(b)
print(f'step span median {statistics.median(spans) / 1e3:.2f} ms, kernel-busy union median {statistics.median(busy) / 1e3:.2f} ms')
by = collections.defaultdict(list)
for s in full:
    c = collections.Counter(); d = collections.defaultdict(list)
    for e in s: d[e['name']].append(e['dur'])
    for n, v in d.items(): by[n].append(v)
rows = []
for n, per_step in by.items():
    flat = [x for v in per_step for x in v]
    rows.append((statistics.mean(sum(v) for v in per_step), statistics.mean(len(v) for v in per_step), min(flat), statistics.median(flat), n))
rows.sort(reverse=True)
tot_min = sum(r[1] * r[2] for r in rows)
print(f'sum of count x min duration: {tot_min / 1e3:.2f} ms per step; launches {sum(r[1] for r in rows):.0f}')
for ms, cnt, mn, med, n in rows[:int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 45]:
    print(f'{ms / 1e3:8.3f} ms {cnt:7.1f} x  min {mn:7.1f} med {med:7.1f} us  {n[:60]} .. {n[-70:] if len(n) > 130 else n[60:]}')
if seq:
    s = full[len(full) // 2]
    t0 = s[0]['ts']
    for i, e in enumerate(s[:seq]):
        gap = e['ts'] - (s[i - 1]['ts'] + s[i - 1]['dur']) if i else 0
        print(f'{i:5d} t={(e["ts"] - t0) / 1e3:8.3f} ms gap {gap:7.1f} dur {e["dur"]:7.1f}  {e["name"][:50]} .. {e["name"][-40:] if len(e["name"]) > 90 else ""}')
