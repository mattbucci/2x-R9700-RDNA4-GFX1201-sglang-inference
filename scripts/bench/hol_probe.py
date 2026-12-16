#!/usr/bin/env python3
"""Head-of-line probe: how long does a long-context user's stream stall when a second request arrives?

Client A holds a cached prefix of `--depth` tokens and streams a turn on it (a multi-turn follow-up, the shape of an
agentic tool-result turn). Client B is the interferer: `short` (a one-line chat request) or `cold-N` (an uncached
N-token prompt, the size of another agent's first turn). Per interferer the probe measures

  A alone      first-token time, the gap between stream events (median, p99, max), events per second
  B alone      first-token time and total time
  A with B     the same for A, split into the windows before B arrives, during B's prefill (B sent until B's first
               token), during B's decode and after B; `stall_s` is the time A's gaps exceed its own median in a window.
               A gap is counted in the window it ends in, so a stream that stops for B's whole prefill shows its stall
               in the decode window; `during_b` (B sent until B done) holds the longest gap whichever part caused it
  B with A     first-token time and total time beside A

A stream event is one SSE delta with text (content or reasoning); a server that flushes several tokens per event
has the same flush in every arm, so windows compare as rates. Every prompt and suffix is unique per run, so no arm
is served from another run's cache. Greedy, ignore_eos.

    hol_probe.py --port 23334 --depth 176000 --interferers short,cold-41000 --runs 3 --out receipt.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def gap_stats(times: list[float], start: float | None = None, end: float | None = None, typical: float | None = None) -> dict:
    """Events inside [start, end) with the gap to the event before each (the first event of a window keeps its gap
    to the last event before the window, so a stall that straddles the window edge is counted where it ends)."""
    rows = [(t, t - times[i - 1]) for i, t in enumerate(times) if i > 0
            and (start is None or t >= start) and (end is None or t < end)]
    if not rows:
        return {"events": 0}
    gaps = sorted(g for _, g in rows)
    span = (end if end is not None else rows[-1][0]) - (start if start is not None else times[0])
    out = {"events": len(rows), "seconds": round(span, 3), "events_per_s": round(len(rows) / span, 2) if span > 0 else None,
           "gap_ms_median": round(statistics.median(gaps) * 1000, 1),
           "gap_ms_p99": round(gaps[min(len(gaps) - 1, int(len(gaps) * 0.99))] * 1000, 1),
           "gap_ms_max": round(gaps[-1] * 1000, 1)}
    if typical is not None:
        out["stall_s"] = round(sum(max(0.0, g - typical) for g in gaps), 3)
    return out


class Stream(threading.Thread):
    """One streamed chat request; `times` are perf_counter stamps of its text events."""

    def __init__(self, base, model, messages, max_tokens, think_off):
        super().__init__(daemon=True)
        self.base, self.stop = base, threading.Event()
        self.body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
                     "stream_options": {"include_usage": True}, "ignore_eos": True}
        if think_off:
            self.body["chat_template_kwargs"] = {"enable_thinking": False}
        self.sent = self.done = None
        self.times, self.usage, self.error, self.text = [], {}, None, []

    def run(self):
        import requests
        self.sent = time.perf_counter()
        try:
            with requests.post(self.base + "/v1/chat/completions", json=self.body, stream=True, timeout=3600) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if self.stop.is_set():
                        break
                    if not line or not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                        continue
                    try:
                        event = json.loads(line[6:])
                    except ValueError:
                        continue
                    if event.get("usage"):
                        self.usage = event["usage"]
                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("content") or delta.get("reasoning_content"):
                            self.times.append(time.perf_counter())
                        if delta.get("content"):
                            self.text.append(delta["content"])
        except Exception as e:  # a probe reports a failed arm; it does not stop the sweep
            self.error = f"{type(e).__name__}: {e}"[:300]
        self.done = time.perf_counter()

    def ttft(self):
        return round(self.times[0] - self.sent, 3) if self.times else None

    def wait_events(self, n, timeout):
        end = time.time() + timeout
        while len(self.times) < n and self.is_alive() and time.time() < end:
            time.sleep(0.01)
        return len(self.times) >= n


def interferer(kind: str, salt: str, mdc) -> tuple[list, int]:
    """(messages, max_tokens) of one interferer request, unique from its first characters."""
    if kind == "short":
        return [{"role": "user", "content": f"{salt}: name three uses of a hash table, one line each."}], 64
    tokens = int(kind.split("-", 1)[1])
    return [{"role": "user", "content": f"Document {salt}.\n" + mdc.build_prompt(tokens)}], 64


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--depth", type=int, default=176000, help="nominal tokens of client A's cached prefix")
    ap.add_argument("--interferers", default="short,cold-41000")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--a-tokens", type=int, default=4096, help="output budget of A's stream (cut once B is done)")
    ap.add_argument("--alone-events", type=int, default=256, help="events of A measured alone")
    ap.add_argument("--after", type=int, default=48, help="B is sent when A has streamed this many events")
    ap.add_argument("--tail-events", type=int, default=48, help="events of A kept after B finishes")
    ap.add_argument("--think-off", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import requests
    import measure_decode_curve as mdc
    import measure_extend_cost as mec
    base = f"http://127.0.0.1:{a.port}"
    model = requests.get(base + "/v1/models", timeout=30).json()["data"][0]["id"]
    out = {"label": a.label, "model": model, "depth_nominal": a.depth, "think_off": a.think_off, "interferers": {}}

    prefix = mdc.build_prompt(a.depth)
    t0 = time.perf_counter()
    _, prime_pt, _, _, prime_text = mec.stream_ttft(base, model, prefix, max_tokens=16)
    out["prefix_tokens"], out["prime_s"] = prime_pt, round(time.perf_counter() - t0, 1)
    print(f"primed {prime_pt} prompt tokens in {out['prime_s']} s", flush=True)
    turn = 0

    def a_stream():
        nonlocal turn
        turn += 1
        suffix = mec.build_suffix(64, f"hol-{a.label}-{turn}", index=turn)
        messages = [{"role": "user", "content": prefix}, {"role": "assistant", "content": prime_text or "Understood."},
                    {"role": "user", "content": suffix + "\nWrite a long, detailed essay about memory hierarchies."}]
        return Stream(base, model, messages, a.a_tokens, a.think_off)

    def finish(s):
        s.stop.set()
        s.join(timeout=120)

    alone = []
    for run in range(a.runs):
        s = a_stream()
        s.start()
        ok = s.wait_events(a.alone_events, 1800)
        finish(s)
        row = {"ttft_s": s.ttft(), "error": s.error, "complete": ok, **gap_stats(s.times)}
        alone.append(row)
        print(f"A alone run {run}: ttft {row['ttft_s']} s, {row.get('events_per_s')} events/s, "
              f"gap median {row.get('gap_ms_median')} ms max {row.get('gap_ms_max')} ms", flush=True)
    out["a_alone"] = alone
    medians = [r["gap_ms_median"] for r in alone if r.get("gap_ms_median") is not None]
    typical = statistics.median(medians) / 1000 if medians else None
    out["a_typical_gap_ms"] = round(typical * 1000, 1) if typical is not None else None

    for kind in [k for k in a.interferers.split(",") if k]:
        rows = []
        for run in range(a.runs):
            messages, maxtok = interferer(kind, f"{a.label}-{kind}-alone-{run}", mdc)
            b = Stream(base, model, messages, maxtok, a.think_off)
            b.start()
            b.join(timeout=3600)
            b_alone = {"ttft_s": b.ttft(), "total_s": round(b.done - b.sent, 3) if b.done else None,
                       "prompt_tokens": b.usage.get("prompt_tokens"), "error": b.error}
            s = a_stream()
            s.start()
            if not s.wait_events(a.after, 1800):
                finish(s)
                rows.append({"b_alone": b_alone, "error": f"A did not reach {a.after} events: {s.error}"})
                continue
            messages, maxtok = interferer(kind, f"{a.label}-{kind}-with-{run}", mdc)
            b = Stream(base, model, messages, maxtok, a.think_off)
            b.start()
            b.join(timeout=3600)
            s.wait_events(len(s.times) + a.tail_events, 600)
            finish(s)
            b_first = b.times[0] if b.times else b.done
            row = {"b_alone": b_alone,
                   "b_with_a": {"ttft_s": b.ttft(), "total_s": round(b.done - b.sent, 3) if b.done else None,
                                "prompt_tokens": b.usage.get("prompt_tokens"),
                                "cached_tokens": (b.usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                                "error": b.error},
                   "a": {"ttft_s": s.ttft(), "error": s.error,
                         "before_b": gap_stats(s.times, None, b.sent, typical),
                         "b_prefill": gap_stats(s.times, b.sent, b_first, typical),
                         "b_decode": gap_stats(s.times, b_first, b.done, typical),
                         "during_b": gap_stats(s.times, b.sent, b.done, typical),
                         "after_b": gap_stats(s.times, b.done, None, typical)}}
            rows.append(row)
            p = row["a"]["during_b"]
            print(f"{kind} run {run}: B ttft {b_alone['ttft_s']} s alone, {row['b_with_a']['ttft_s']} s beside A | "
                  f"A while B ran: longest gap {p.get('gap_ms_max')} ms, stall {p.get('stall_s')} s | "
                  f"A during B's decode: {row['a']['b_decode'].get('events_per_s')} events/s "
                  f"(alone {alone[-1].get('events_per_s')})", flush=True)
        out["interferers"][kind] = rows
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
