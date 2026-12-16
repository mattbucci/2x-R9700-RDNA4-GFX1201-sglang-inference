#!/usr/bin/env python3
"""Table of sessions_replay.py results. usage: replay_summary.py <dir> <trace tag>... ; reads <dir>/<arm>-<tag>.json"""
import glob, json, os, sys
d, tags = sys.argv[1], sys.argv[2:]
for tag in tags:
    print(f"== trace {tag}")
    print(f"{'arm':14s} {'wall s':>7s} {'session s':>9s} {'turns':>5s} {'err':>3s} {'cold':>4s} {'cold wait s':>11s} {'re-reads':>8s} {'re-read tok':>11s} "
          f"{'cached':>7s} {'ttft p90':>8s} {'max':>6s} {'>=100%: turns/cold':>18s} {'>=110%: turns/cold':>18s} {'mismatch id/size/out':>20s}")
    for f in sorted(glob.glob(f"{d}/*-{tag}.json"), key=os.path.getmtime):
        s = json.load(open(f))["summary"]; L = s.get("by_live_prompt_share_of_pool") or {}
        def band(k):
            b = L.get(k) or {}
            return f"{b.get('turns', 0)}/{b.get('cold', 0)}"
        print(f"{os.path.basename(f)[:-len(tag) - 6]:14s} {s['wall_s']:7.0f} {s['session_s_sum']:9.0f} {s['turns']:5d} {s['errors']:3d} {s['cold_turns']:4d} "
              f"{s['cold_wait_s']:11.0f} {s['rereads']:8d} {s['reread_tokens']:11d} {100 * (s['cached_share'] or 0):6.1f}% {s['ttft_p90'] or 0:8.2f} "
              f"{s['ttft_max'] or 0:6.1f} {band('100'):>18s} {band('110'):>18s} {s['id_mismatches']:>8d}/{s['size_mismatches']}/{s['output_short']}")
