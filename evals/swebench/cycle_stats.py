#!/usr/bin/env python3
"""Tool-call cycles in the oh-my-pi sessions of SWE-bench lanes, by how each session ended.

The counting is `session_stats.py` beside this file, taken unchanged from the M4 repo (`session()`: the longest
stretch in which every turn's tool calls equal those one to four turns earlier, and omp's own loop interrupts). This
file joins a lane's instances to their session files and to the lane's verdicts: lanes here keep one session store
for all runs (`<store>/--work-repo-<hash>--/<timestamp>_<id>.jsonl`), and an instance's file is the one whose
timestamp falls inside the rollout window that `logs/<instance>.log` records (`tree=/work/repo-<hash>`,
`# elapsed`, the log's mtime). A session ended at the wall when the log's `# returncode` is 124.

    cycle_stats.py <omp store> <out.json> [--verdicts ids.txt] [--instances] name=<run dir> [name=<run dir> ...]

`--verdicts` adds one row per listed instance and cell (resolved / unresolved / empty, wall, seconds);
`--instances` keeps every session in the JSON instead of only those with a cycle.
"""
from __future__ import annotations

import calendar
import collections
import glob
import json
import os
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_stats as m4  # noqa: E402

WALL = 1790.0   # seconds: the wall, for a log without a `# returncode` line (the wall kill is return code 124)
CYCLE = 10      # turns: the M4 scorecard's threshold for "in a cycle"
CLASSES = ["resolved, finished", "unresolved, finished", "resolved, at the wall", "at the wall, wrong patch",
           "at the wall, empty patch"]


def stamp(name: str):
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d)-(\d\d)-(\d\d)", name)
    return calendar.timegm(tuple(int(x) for x in m.groups()) + (0, 0, 0)) if m else None


def store_index(store: str) -> dict:
    """tree hash -> [(start time, session file)]"""
    idx = collections.defaultdict(list)
    for d in glob.glob(store + "/--work-repo-*--"):
        h = re.search(r"repo-([0-9a-f]+)", d).group(1)
        for f in glob.glob(d + "/*.jsonl"):
            t = stamp(os.path.basename(f))
            if t:
                idx[h].append((t, f))
    return idx


def rows_of(path: str):
    if not os.path.isfile(path):
        return
    for line in open(path, errors="replace"):
        try:
            yield json.loads(line)
        except ValueError:
            pass


def timing(path: str, cycle: int, period: int) -> dict:
    """Reasoning share of output tokens, request seconds, and the request seconds inside the longest cycle."""
    turns, reason, out = [], 0, 0
    for row in rows_of(path):
        m = row.get("message") or {}
        if m.get("role") != "assistant":
            continue
        u = m.get("usage") or {}
        reason += u.get("reasoningTokens", 0) or 0
        out += u.get("output", 0) or 0
        blocks = [b for b in (m.get("content") or []) if isinstance(b, dict)]
        key = "|".join(sorted(m4.call_key(b.get("name") or "?", b.get("arguments") or {})
                              for b in blocks if b.get("type") == "toolCall"))
        turns.append((key, (m.get("duration") or 0) / 1000))
    inside, run = 0.0, 0
    if cycle >= CYCLE:
        for i in range(period, len(turns)):
            run = run + 1 if turns[i][0] and turns[i][0] == turns[i - period][0] else 0
            if run + period == cycle:
                inside = max(inside, sum(x[1] for x in turns[i - cycle + 1:i + 1]))
    return {"reasoning_share": round(reason / out, 3) if out else None,
            "request_s": round(sum(x[1] for x in turns), 1), "cycle_request_s": round(inside, 1)}


def lane(run: str, idx: dict) -> tuple[dict, dict]:
    """instance -> counts and verdict for one run directory, and how the join went."""
    scores = {s.get("instance_id"): bool(s.get("resolved")) for s in rows_of(run + "/scores.jsonl")}
    patch = {p.get("instance_id"): bool((p.get("model_patch") or "").strip())
             for p in rows_of(run + "/predictions.jsonl")}
    rows, join = {}, {"several_session_files": 0, "no_session_file": 0}
    for log in sorted(glob.glob(run + "/logs/*.log")):
        iid = os.path.basename(log)[:-4]
        if iid not in patch:
            continue
        text = open(log, errors="replace").read()
        tree = re.search(r"tree=/work/repo-([0-9a-f]+)", text)
        elapsed = re.search(r"# elapsed ([\d.]+)s", text)
        if not tree or not elapsed:
            join["no_session_file"] += 1
            continue
        seconds = float(elapsed.group(1))
        end = os.path.getmtime(log)
        files = [f for t, f in sorted(idx.get(tree.group(1), [])) if end - seconds - 30 <= t <= end]
        if not files:
            join["no_session_file"] += 1
            continue
        join["several_session_files"] += len(files) > 1
        best, path = max(((m4.session(Path(f)), f) for f in files), key=lambda x: x[0]["turns"])
        rc = re.search(r"# returncode (-?\d+)", text)
        wall, resolved = (rc.group(1) == "124") if rc else seconds >= WALL, scores.get(iid, False)
        if wall:
            cls = "resolved, at the wall" if resolved else \
                ("at the wall, wrong patch" if patch[iid] else "at the wall, empty patch")
        else:
            cls = "resolved, finished" if resolved else "unresolved, finished"
        rows[iid] = {"cls": cls, "wall": wall, "resolved": resolved, "patch": patch[iid], "seconds": round(seconds),
                     "turns": best["turns"], "cycle": best["cycle"], "period": best["period"],
                     "redirects": best["redirects"], "repeat": best["repeat"],
                     **timing(path, best["cycle"], best["period"])}
    return rows, join


def summary(rows: dict) -> dict:
    def part(ss):
        cyc = [s for s in ss if s["cycle"] >= CYCLE]
        shares = [s["reasoning_share"] for s in ss if s["reasoning_share"] is not None]
        return {"sessions": len(ss), "with_cycle": len(cyc), "turns": sum(s["turns"] for s in ss),
                "turns_in_cycles": sum(s["cycle"] for s in cyc), "request_s": round(sum(s["request_s"] for s in ss)),
                "cycle_request_s": round(sum(s["cycle_request_s"] for s in cyc)),
                "redirects": sum(s["redirects"] for s in ss),
                "sessions_with_a_redirect": sum(1 for s in ss if s["redirects"]),
                "longest_cycle": max((s["cycle"] for s in ss), default=0),
                "median_reasoning_share": round(statistics.median(shares), 3) if shares else None}
    everyone = list(rows.values())
    return {"totals": part(everyone) | {"at_the_wall": sum(s["wall"] for s in everyone),
                                        "cycle_at_the_wall": sum(s["wall"] for s in everyone if s["cycle"] >= CYCLE)},
            "by_outcome": {c: part([s for s in everyone if s["cls"] == c]) for c in CLASSES}}


def verdict(s: dict | None):
    if s is None:
        return None
    return {"verdict": "resolved" if s["resolved"] else ("unresolved" if s["patch"] else "empty"),
            "at_wall": s["wall"], "seconds": s["seconds"], "cycle": s["cycle"]}


def main():
    args = sys.argv[1:]
    keep_all = "--instances" in args
    args = [a for a in args if a != "--instances"]
    ids = None
    if "--verdicts" in args:
        i = args.index("--verdicts")
        ids = [x.strip() for x in open(args[i + 1]) if x.strip()]
        del args[i:i + 2]
    if len(args) < 3:
        sys.exit(__doc__)
    idx = store_index(args[0])
    out = {"cycle": f"{CYCLE}+ turns whose tool calls equal those 1 to {m4.MAX_PERIOD} turns earlier",
           "wall": "return code 124", "cells": {}}
    every = {}
    for name, run in (a.split("=", 1) for a in args[2:]):
        rows, join = lane(run.rstrip("/"), idx)
        every[name] = rows
        s = summary(rows)
        keep = rows if keep_all else {k: v for k, v in rows.items() if v["cycle"] >= CYCLE}
        out["cells"][name] = {**s, "join": join, "instances": keep}
        t = s["totals"]
        print(f"{name}: {t['sessions']} sessions, {t['at_the_wall']} at the wall | cycle of {CYCLE}+ turns in "
              f"{t['with_cycle']} ({t['cycle_at_the_wall']} at the wall), {t['turns_in_cycles']} of {t['turns']} turns, "
              f"{t['cycle_request_s']} of {t['request_s']} request s | longest cycle {t['longest_cycle']} | "
              f"omp interrupts {t['redirects']} in {t['sessions_with_a_redirect']} sessions | "
              f"reasoning share {t['median_reasoning_share']} | no session file {join['no_session_file']}")
        for c in CLASSES:
            b = s["by_outcome"][c]
            print(f"    {c:26s} {b['sessions']:4d} sessions | cycle {b['with_cycle']:3d} | turns in cycles "
                  f"{b['turns_in_cycles']:5d} of {b['turns']:6d} | interrupts {b['redirects']:4d}")
    if ids:
        out["verdicts"] = {i: {name: verdict(rows.get(i)) for name, rows in every.items()} for i in ids}
        for name in every:
            vs = [v[name]["verdict"] for v in out["verdicts"].values() if v[name]]
            print(f"verdicts {name}: {len(vs)} of {len(ids)} | "
                  + ", ".join(f"{k} {vs.count(k)}" for k in ("resolved", "unresolved", "empty")))
    with open(args[1], "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
