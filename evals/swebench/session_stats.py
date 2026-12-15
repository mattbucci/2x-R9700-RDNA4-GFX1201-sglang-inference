#!/usr/bin/env python3
"""What the sessions of an omp cell did: turns, tool calls, test runs, loops.

A cell's resolve count says how many patches pass. This says how the sessions
got there, from the session files omp writes (`<run>/sessions/<instance>/*.jsonl`)
and the rollout log:

  env        whether the instance's test environment was built (rollout.log)
  end        `own` when the model ended the session, `cap` at the time limit
  turns      assistant messages; `out` their output tokens, `think` the share
             of turns that carry a reasoning block
  ctx        the largest prompt a turn was sent, in tokens
  tests      bash calls that run a test runner (pytest, runtests.py, tox, unittest)
  repeat     how often the session's most repeated tool call was made
  cycle      turns in the session's longest stretch of calls that repeat with
             a period of 1 to 4 turns (`git diff`, `sed -n`, `git diff`, ...);
             omp interrupts five identical calls in a row (`redirects` in
             --json counts those), which a longer period never trips

    python3 evals/swebench/session_stats.py runs/<cell> [runs/<cell> ...]
    python3 evals/swebench/session_stats.py runs/<cell> --instances   # one row per session
    python3 evals/swebench/session_stats.py runs/<cell> --json
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
from pathlib import Path

TEST_RUN = re.compile(r"(^|[\s;&|/(])(pytest|py\.test|tox|runtests\.py|unittest|nosetests)\b")
BASH_KIND = [("sed -n", re.compile(r"^\s*sed\s+-n\b")), ("python", re.compile(r"^\s*(\S*/)?python[\d.]*\b")),
             ("git", re.compile(r"^\s*git\b")), ("grep", re.compile(r"^\s*(grep|rg)\b")),
             ("cat", re.compile(r"^\s*(cat|head|tail)\b")), ("find/ls", re.compile(r"^\s*(find|ls)\b"))]


def command_of(args) -> str:
    """The shell text of a bash call (omp names the field `command`)."""
    if isinstance(args, dict):
        return str(args.get("command") or args.get("cmd") or "")
    return ""


def call_key(name, args) -> str:
    """Identity of a call for repeat counting: the tool and its arguments
    without the free-text intent omp attaches."""
    if isinstance(args, dict):
        args = {k: v for k, v in args.items() if k not in ("i", "intent", "description")}
    return f"{name} {json.dumps(args, sort_keys=True)}"


MAX_PERIOD = 4
REDIRECT = "tool-call-loop-redirect"


def longest_cycle(turns: list[str]) -> tuple[int, int]:
    """(turns, period) of the longest stretch in which every turn's calls equal
    those `period` turns earlier, for the shortest such period up to MAX_PERIOD.
    A stretch counts from its second lap: one repeat of a call is not a loop."""
    best = (0, 0)
    for period in range(1, MAX_PERIOD + 1):
        run = 0
        for i in range(period, len(turns)):
            run = run + 1 if turns[i] and turns[i] == turns[i - period] else 0
            if run >= period and run + period > best[0]:
                best = (run + period, period)
    return best


def session(path: Path) -> dict:
    """Counts for one session file."""
    turns = out = thinking_turns = ctx = tests = 0
    tools, bash, calls = collections.Counter(), collections.Counter(), collections.Counter()
    stop, redirects, per_turn = None, 0, []
    for line in path.open(errors="replace"):
        if REDIRECT in line and line.startswith('{"type":"custom_message"'):
            redirects += 1
        if '"assistant"' not in line:
            continue
        try:
            m = json.loads(line).get("message")
        except ValueError:
            continue
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        turns += 1
        usage = m.get("usage") or {}
        out += int(usage.get("output") or 0)
        ctx = max(ctx, int(usage.get("input") or 0))
        stop = m.get("stopReason")
        blocks = [b for b in (m.get("content") or []) if isinstance(b, dict)]
        thinking_turns += any(b.get("type") == "thinking" and (b.get("thinking") or "").strip() for b in blocks)
        per_turn.append("|".join(sorted(call_key(b.get("name") or "?", b.get("arguments") or {})
                                        for b in blocks if b.get("type") == "toolCall")))
        for b in blocks:
            if b.get("type") != "toolCall":
                continue
            name, args = b.get("name") or "?", b.get("arguments") or {}
            tools[name] += 1
            calls[call_key(name, args)] += 1
            if name == "bash":
                cmd = command_of(args)
                tests += bool(TEST_RUN.search(cmd))
                bash[next((k for k, rx in BASH_KIND if rx.search(cmd)), "other")] += 1
    cycle, period = longest_cycle(per_turn)
    return {"turns": turns, "out": out, "thinking_turns": thinking_turns, "ctx": ctx, "tests": tests,
            "tools": dict(tools), "bash": dict(bash), "repeat": max(calls.values(), default=0), "stop": stop,
            "cycle": cycle, "period": period, "redirects": redirects}


def rollout_log(run: Path) -> dict:
    """instance -> {env, rc, seconds} from rollout.log (and part logs beside it)."""
    rows, cur = {}, None
    for log in sorted(run.glob("*rollout.log")):
        for line in log.open(errors="replace"):
            m = re.match(r"\[\d+/\d+\] (\S+)", line)
            if m:
                cur = rows.setdefault(m.group(1), {})
            elif cur is not None and "env:" in line and "setup committed" not in line:
                cur["env"] = "venv ready" in line
            elif cur is not None and (m := re.search(r"done rc=(-?\d+) elapsed=([\d.]+)s", line)):
                cur["rc"], cur["seconds"] = int(m.group(1)), float(m.group(2))
    return rows


def prediction_rows(run: Path) -> dict:
    """instance -> {env, rc, seconds} from predictions.jsonl, for the fields its rows carry."""
    rows, path = {}, run / "predictions.jsonl"
    for line in path.open() if path.is_file() else []:
        if not line.strip():
            continue
        p = json.loads(line)
        row = rows.setdefault(p["instance_id"], {})
        if p.get("test_env") is not None:
            row["env"] = bool(p["test_env"])
        if p.get("rollout_returncode") is not None:
            row["rc"] = p["rollout_returncode"]
        if p.get("rollout_seconds") is not None:
            row["seconds"] = float(p["rollout_seconds"])
    return rows


def cell(run: Path) -> dict:
    log, rows = rollout_log(run), {}
    for name, row in prediction_rows(run).items():
        log.setdefault(name, {}).update(row)
    for d in sorted((run / "sessions").iterdir()) if (run / "sessions").is_dir() else []:
        files = sorted(d.glob("*.jsonl"))
        if not files:
            continue
        s = session(files[-1])
        s.update(log.get(d.name, {}))
        s["end"] = "cap" if s.get("rc") == 124 else ("own" if s["stop"] == "stop" else (s["stop"] or "?"))
        rows[d.name] = s
    return rows


def totals(rows: dict) -> dict:
    n = len(rows)
    tools, bash = collections.Counter(), collections.Counter()
    for s in rows.values():
        tools.update(s["tools"])
        bash.update(s["bash"])
    turns = sum(s["turns"] for s in rows.values())
    return {
        "sessions": n,
        "env": sum(1 for s in rows.values() if s.get("env")),
        "own_end": sum(1 for s in rows.values() if s["end"] == "own"),
        "cap": sum(1 for s in rows.values() if s["end"] == "cap"),
        "turns": turns,
        "out_per_turn": round(sum(s["out"] for s in rows.values()) / turns) if turns else 0,
        "thinking_share": round(sum(s["thinking_turns"] for s in rows.values()) / turns, 2) if turns else 0.0,
        "median_s": round(statistics.median([s["seconds"] for s in rows.values() if "seconds" in s] or [0])),
        "ran_tests": sum(1 for s in rows.values() if s["tests"]),
        "test_runs": sum(s["tests"] for s in rows.values()),
        "repeat_17": sum(1 for s in rows.values() if s["repeat"] >= 17),
        "cycle_10": sum(1 for s in rows.values() if s["cycle"] >= 10),
        "cycle_turns": sum(s["cycle"] for s in rows.values() if s["cycle"] >= 10),
        "redirects": sum(s["redirects"] for s in rows.values()),
        "tools": dict(tools.most_common()),
        "bash": dict(bash.most_common()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--instances", action="store_true", help="one row per session")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    cells = {r.rstrip("/"): cell(Path(r)) for r in a.runs}
    if a.json:
        json.dump({r: {"totals": totals(rows), "instances": rows} for r, rows in cells.items()}, sys.stdout, indent=1)
        print()
        return
    print("| Cell | sessions | env built | ended on their own | at the cap | turns | output tok / turn | turns with "
          "reasoning | median s | sessions that ran tests | test runs | sessions with a call repeated 17+ times | "
          "sessions with a cycle of 10+ turns | turns in those cycles | omp loop interrupts |")
    print("|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for r, rows in cells.items():
        t = totals(rows)
        print(f"| `{Path(r).name}` | {t['sessions']} | {t['env']} | {t['own_end']} | {t['cap']} | {t['turns']} | "
              f"{t['out_per_turn']} | {t['thinking_share']:.0%} | {t['median_s']} | {t['ran_tests']} | "
              f"{t['test_runs']} | {t['repeat_17']} | {t['cycle_10']} | {t['cycle_turns']} | {t['redirects']} |")
    for r, rows in cells.items():
        t = totals(rows)
        print(f"\n`{Path(r).name}` tool calls: " + ", ".join(f"`{k}` {v}" for k, v in t["tools"].items()))
        print("bash calls by first command: " + ", ".join(f"{k} {v}" for k, v in t["bash"].items()))
        if a.instances:
            print("\n| Instance | env | end | s | turns | out tok | ctx | tests | repeat | cycle (period) |")
            print("|---|:-:|:-:|--:|--:|--:|--:|--:|--:|--:|")
            for name, s in rows.items():
                env = {True: "yes", False: "no"}.get(s.get("env"), "?")
                print(f"| `{name}` | {env} | {s['end']} | {s.get('seconds', 0):.0f} | {s['turns']} | {s['out']} | "
                      f"{s['ctx']} | {s['tests']} | {s['repeat']} | "
                      + (f"{s['cycle']} ({s['period']}) |" if s["cycle"] else "· |"))


if __name__ == "__main__":
    main()
