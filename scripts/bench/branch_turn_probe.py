#!/usr/bin/env python3
"""Does a turn on a cached prefix stay a cache hit when turns branch, repeat or are cut off?

A session is one long first message (`--depth` tokens, unique per arm), a short primed reply, then `--turns` turns.
Arms differ in how a turn relates to the one before it and in how it ends:

  append         each turn extends the whole conversation so far (the shape of an agent session)
  append-abort   the same, but the client disconnects after `--abort-events` stream events and keeps the partial reply
  branch         each turn replaces the last user message (edit, or sub-requests that share a prefix)
  branch-abort   the same, the client disconnects after `--abort-events` stream events
  repeat         the identical request every turn (regenerate)

Per turn the probe records the first-token time, the prompt tokens and, where the server reports them
(`--enable-cache-report`), the cached tokens. A turn that re-reads the prefix shows the cold first-token time of the
prime. Greedy; a completed turn ends where the model ends it, within `--tokens`.

An arm may carry a length, `branch:1536` or `branch-abort:320`: a completed turn then generates exactly that many
tokens (ignore_eos), and a cut-off turn is cut after that many stream events. The length of the turn before a branch
matters on models with sliding-window layers: the window of the turn that hit the cache moves on as it generates.

    branch_turn_probe.py --port 23334 --depth 48000 --turns 6 --out receipt.json
    branch_turn_probe.py --port 23334 --arms branch:256,branch:1536,append:1536 --out receipt.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ARMS = ("append", "append-abort", "branch", "branch-abort", "repeat")


def turn_messages(arm: str, history: list, prefix_messages: list, suffix: str, first_suffix: str) -> list:
    """The messages of one turn: `history` for the append arms, the primed prefix for the others."""
    question = "\nAnswer in two sentences: what does this tool result say?"
    if arm.startswith("append"):
        return history + [{"role": "user", "content": suffix + question}]
    if arm == "repeat":
        return prefix_messages + [{"role": "user", "content": first_suffix + question}]
    return prefix_messages + [{"role": "user", "content": suffix + question}]


def parse_arm(spec: str) -> tuple[str, int | None]:
    """('branch', 1536) for 'branch:1536', ('branch', None) for 'branch'."""
    name, _, length = spec.partition(":")
    if name not in ARMS:
        raise SystemExit(f"unknown arm {spec}")
    return name, (int(length) if length else None)


def verdict(rows: list, cold_s: float) -> dict:
    """Turns whose first token took over half of the cold prime: those re-read the prefix."""
    waits = [r["ttft_s"] for r in rows if r.get("ttft_s") is not None]
    rereads = [r["turn"] for r in rows if r.get("ttft_s") is not None and r["ttft_s"] > 0.5 * cold_s]
    return {"n_turns": len(rows), "measured": len(waits), "rereads": len(rereads), "reread_turns": rereads,
            "ttft_s": [r.get("ttft_s") for r in rows]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--depth", type=int, default=48000, help="nominal tokens of the session's first message")
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--tokens", type=int, default=48, help="output budget of a completed turn")
    ap.add_argument("--abort-events", type=int, default=16, help="stream events before the client disconnects")
    ap.add_argument("--think-off", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import requests
    import measure_decode_curve as mdc
    import measure_extend_cost as mec
    from hol_probe import Stream
    base = f"http://127.0.0.1:{a.port}"
    model = requests.get(base + "/v1/models", timeout=30).json()["data"][0]["id"]
    out = {"label": a.label, "model": model, "depth_nominal": a.depth, "think_off": a.think_off, "arms": {}}

    for number, spec in enumerate([x for x in a.arms.split(",") if x]):
        arm, length = parse_arm(spec)
        # The arm's name leads the document, so no arm is served from another arm's cache.
        prefix = f"Session {a.label}-{spec}-{number}.\n" + mdc.build_prompt(a.depth)
        t0 = time.perf_counter()
        _, prime_pt, _, _, prime_text = mec.stream_ttft(base, model, prefix, max_tokens=16)
        cold_s = round(time.perf_counter() - t0, 2)
        prefix_messages = [{"role": "user", "content": prefix}, {"role": "assistant", "content": prime_text or "Understood."}]
        history, rows = list(prefix_messages), []
        first_suffix = mec.build_suffix(64, f"turn-{a.label}-{spec}-1", index=1)
        for turn in range(1, a.turns + 1):
            suffix = mec.build_suffix(64, f"turn-{a.label}-{spec}-{turn}", index=turn)
            messages = turn_messages(arm, history, prefix_messages, suffix, first_suffix)
            abort = arm.endswith("-abort")
            budget = 16384 if abort else (length or a.tokens)
            s = Stream(base, model, messages, budget, a.think_off)
            s.body["ignore_eos"] = abort or length is not None  # without a length a completed turn ends itself
            s.start()
            if abort:
                s.wait_events(length or a.abort_events, 3600)
                s.stop.set()
            s.join(timeout=3600)
            usage = s.usage or {}
            row = {"turn": turn, "ttft_s": s.ttft(), "events": len(s.times), "aborted": abort, "error": s.error,
                   "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                   "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens")}
            rows.append(row)
            if arm.startswith("append"):
                history = messages + [{"role": "assistant", "content": "".join(s.text) or "Understood."}]
            time.sleep(1.0)  # let the server finish the request (or notice the disconnect) before the next turn
        out["arms"][spec] = {"arm": arm, "length": length, "prefix_tokens": prime_pt, "cold_s": cold_s, "turns": rows,
                             **verdict(rows, cold_s)}
        v = out["arms"][spec]
        print(f"{spec}: prefix {prime_pt} tokens, cold {cold_s} s | re-reads {v['rereads']} of {v['measured']} "
              f"(turns {v['reread_turns']}) | first-token s {v['ttft_s']} | cached {[r['cached_tokens'] for r in rows]}", flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
