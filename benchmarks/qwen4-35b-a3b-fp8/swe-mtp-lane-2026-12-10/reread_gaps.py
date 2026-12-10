"""When do agent sessions re-read their prompt? Per cell: turns by the idle gap before them (the tool run between
two requests), and the share of each gap bucket that came back cold (first token after 4 s or more on a prompt of
12,000 tokens or more).

usage: reread_gaps.py <omp sessions store> <out.json> <label>=<run dir>...
"""
import calendar, glob, json, os, re, sys

store, out, cells = sys.argv[1], sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]]


def ts(name):
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d)-(\d\d)-(\d\d)", name)
    return calendar.timegm(tuple(int(x) for x in m.groups()) + (0, 0, 0)) if m else None


idx = {}
for d in glob.glob(store + "/--work-repo-*--"):
    h = re.search(r"repo-([0-9a-f]+)", d).group(1)
    idx[h] = sorted((ts(os.path.basename(f)), f) for f in glob.glob(d + "/*.jsonl") if ts(os.path.basename(f)))

BUCKETS = [(0, 2), (2, 10), (10, 30), (30, 60), (60, 120), (120, 300), (300, 1e9)]
res = {}
for label, run in cells:
    turns = []
    for lf in sorted(glob.glob(run + "/logs/*.log")):
        txt = open(lf, errors="replace").read()
        h = re.search(r"tree=/work/repo-([0-9a-f]+)", txt); el = re.search(r"# elapsed ([\d.]+)s", txt)
        if not h or not el:
            continue
        end = os.path.getmtime(lf); start = end - float(el.group(1))
        for t, f in idx.get(h.group(1), []):
            if not (start - 30 <= t <= end):
                continue
            prev_done = None; prev_epoch = None; first = True
            for line in open(f, errors="replace"):
                try:
                    o = json.loads(line)
                except ValueError:
                    continue
                mm = o.get("message") or {}
                if mm.get("role") != "assistant" or not mm.get("timestamp"):
                    continue
                u = mm.get("usage") or {}
                prompt = (u.get("input") or 0) + (u.get("cacheRead") or 0)
                epoch = (mm.get("contextSnapshot") or {}).get("compactionEpoch")
                gap = (mm["timestamp"] - prev_done) / 1000 if prev_done else None
                turns.append(dict(first=first, gap=gap, prompt=prompt, ttft=(mm.get("ttft") or 0) / 1000,
                                  compacted=(prev_epoch is not None and epoch != prev_epoch)))
                prev_done = mm.get("completedAt") or (mm["timestamp"] + (mm.get("duration") or 0)); prev_epoch = epoch; first = False
    later = [x for x in turns if not x["first"] and x["gap"] is not None]
    deep = [x for x in later if x["prompt"] >= 12000]
    cold = [x for x in deep if x["ttft"] >= 4.0]
    rows = []
    for lo, hi in BUCKETS:
        b = [x for x in deep if lo <= x["gap"] < hi]; c = [x for x in b if x["ttft"] >= 4.0]
        rows.append(dict(gap_s=[lo, hi if hi < 1e9 else None], turns=len(b), cold=len(c), cold_share=round(len(c) / len(b), 4) if b else None,
                         cold_ttft_s=round(sum(x["ttft"] for x in c), 1)))
    firsts = [x for x in turns if x["first"]]
    res[label] = dict(turns=len(turns), deep_turns=len(deep), cold_deep_turns=len(cold), cold_after_compaction=sum(1 for x in cold if x["compacted"]),
                      compactions=sum(1 for x in later if x["compacted"]), first_turns=len(firsts),
                      first_turn_ttft_median_s=round(sorted(x["ttft"] for x in firsts)[len(firsts) // 2], 2) if firsts else None,
                      first_turn_ttft_sum_s=round(sum(x["ttft"] for x in firsts), 1),
                      cold_prompt_median=sorted(x["prompt"] for x in cold)[len(cold) // 2] if cold else None, by_gap=rows)
    r = res[label]
    print(f"{label}: {r['turns']} turns, {r['deep_turns']} on prompts of 12K+ tokens, {r['cold_deep_turns']} of those cold "
          f"({r['cold_after_compaction']} right after a compaction; {r['compactions']} compactions in all), median cold prompt {r['cold_prompt_median']}; "
          f"first turns: {r['first_turns']}, median first-token wait {r['first_turn_ttft_median_s']} s, summed {r['first_turn_ttft_sum_s']} s")
    for b in rows:
        hi = b["gap_s"][1]
        print(f"    gap {b['gap_s'][0]:>3.0f} to {str(hi) if hi else 'more':>5s} s: {b['turns']:6d} turns, {b['cold']:4d} cold ({100 * (b['cold_share'] or 0):5.1f} %), cold wait {b['cold_ttft_s']:7.1f} s")
json.dump(dict(what="turns on prompts of 12,000 tokens or more by the idle gap before them; cold = first token after 4 s or more", cells=res),
          open(out, "w"), indent=1)
