#!/usr/bin/env python3
"""Several long agent-shaped sessions against one server, sized to press on the token pool and the state cache.

usage: sessions_pressure.py <port> <out.json> [--sessions 6] [--base-tokens 40000] [--turns 14]
           [--turn-tokens 1200] [--max-tokens 400] [--effort low] [--tool-s 1,3] [--long-tool-s 40]
           [--long-turns 2] [--seed 1] [--label x]

Each session is its own thread: a first prompt holding a unique document of --base-tokens tokens, then --turns
turns. A turn appends the assistant's last answer (without its reasoning, as agent scaffolds do) and a "tool
output" of --turn-tokens tokens that starts with a unique code, then asks for the code of an earlier tool output,
so every answer can be checked against the context. Between turns a session sleeps a tool time drawn from
--tool-s; --long-turns of its turns sleep --long-tool-s instead (a slow test run), staggered across sessions so
the others keep the server busy meanwhile. Requests stream, so the wait for the first token is measured.

The output holds one row per turn (prompt and cached tokens as the server reports them, first-token wait, total
time, answer check) and a summary: session wall time, first-token wait in total and by quantile, cold turns
(first token after 4 s or more, past the first prompt), prompt tokens read from cache, and answer accuracy.
"""
import argparse, json, random, sys, threading, time, urllib.request

WORDS = ("time year people way day man thing woman life child world school state family student group country "
         "problem hand part place case week company system program question work government number night point home "
         "water room mother area money story fact month lot right study book eye job word business issue side kind "
         "head house service friend father power hour game line end member law car city community name president "
         "team minute idea kid body information back parent face others level office door health person art war "
         "history party result change morning reason research girl guy moment air teacher force education foot boy "
         "age policy music market sense nation plan college interest death experience effect class control field "
         "development role effort rate heart drug show leader light voice wife police mind price report decision "
         "son view relationship town road arm difference value building action season society tax director position "
         "player record paper space ground form event official matter center couple site project activity star table "
         "need court oil situation cost industry figure street image phone data picture practice piece land product "
         "doctor wall patient worker news test movie north love step window").split()


def text(rng, words):
    out = []
    while len(out) < words:
        n = rng.randint(6, 14)
        s = [rng.choice(WORDS) for _ in range(n)]
        s[0] = s[0].capitalize()
        out.extend(s[:-1] + [s[-1] + "."])
    return " ".join(out[:words])


def post_stream(port, body, timeout):
    """One streamed chat completion: (first-token seconds, total seconds, content, reasoning chars, usage)."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time(); first = None; content = []; reasoning = 0; usage = {}; finish = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                o = json.loads(data)
            except ValueError:
                continue
            if o.get("usage"):
                usage = o["usage"]
            for ch in o.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or ""
                think = d.get("reasoning_content") or ""
                if (piece or think) and first is None:
                    first = time.time() - t0
                content.append(piece); reasoning += len(think)
                finish = ch.get("finish_reason") or finish
    return first, time.time() - t0, "".join(content), reasoning, usage, finish


def tokens_per_word(port, model):
    sample = text(random.Random(7), 3000)
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/tokenize",
                                     json.dumps({"model": model, "prompt": sample}).encode(),
                                     {"Content-Type": "application/json"})
        o = json.load(urllib.request.urlopen(req, timeout=60))
        n = o.get("count") or len(o.get("tokens") or [])
        if n > 1000:
            return n / 3000
    except Exception as e:  # noqa: BLE001 - the ratio below is a safe fallback
        print(f"tokenize failed ({e}); assuming 1.15 tokens per word", flush=True)
    return 1.15


def main():
    p = argparse.ArgumentParser()
    p.add_argument("port", type=int); p.add_argument("out")
    p.add_argument("--sessions", type=int, default=6); p.add_argument("--base-tokens", type=int, default=40000)
    p.add_argument("--turns", type=int, default=14); p.add_argument("--turn-tokens", type=int, default=1200)
    p.add_argument("--max-tokens", type=int, default=400); p.add_argument("--effort", default="low")
    p.add_argument("--tool-s", default="1,3"); p.add_argument("--long-tool-s", type=float, default=40.0)
    p.add_argument("--long-turns", type=int, default=2); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--label", default=""); p.add_argument("--timeout", type=float, default=900.0)
    a = p.parse_args()
    lo, hi = (float(x) for x in a.tool_s.split(","))
    model = json.load(urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=30))["data"][0]["id"]
    tpw = tokens_per_word(a.port, model)
    print(f"model {model}, {tpw:.3f} tokens per word", flush=True)
    rows = []; lock = threading.Lock(); walls = {}

    def session(k):
        rng = random.Random(a.seed * 1000 + k)
        codes = {}
        def code(i):
            codes[i] = f"S{k}T{i}-{rng.randint(1000, 9999)}"
            return codes[i]
        sys_msg = ("You are a careful assistant in a long tool-using session. Every tool output starts with a code "
                   "of the form S<session>T<number>-<digits>. When asked for a code, answer with the code alone.")
        doc = f"Tool output 0 starts with the code {code(0)}.\n" + text(rng, int(a.base_tokens / tpw))
        msgs = [{"role": "system", "content": sys_msg},
                {"role": "user", "content": f"Session {k}. Tool output 0:\n{doc}\n\nWhat is the code of tool output 0?"}]
        ask = 0
        # Slow tool calls sit at turns spread over the session and shifted per session.
        long_at = {1 + (k + j * max(1, a.turns // max(1, a.long_turns))) % a.turns for j in range(a.long_turns)}
        t_start = time.time()
        for t in range(a.turns + 1):
            body = {"model": model, "messages": msgs, "max_tokens": a.max_tokens, "temperature": 0, "stream": True,
                    "stream_options": {"include_usage": True}, "reasoning_effort": a.effort}
            row = {"session": k, "turn": t, "ask": ask, "expect": codes[ask], "t": round(time.time() - t_start, 2)}
            try:
                first, total, content, reasoning, usage, finish = post_stream(a.port, body, a.timeout)
                det = usage.get("prompt_tokens_details") or {}
                row.update(ttft_s=round(first, 3) if first is not None else None, total_s=round(total, 3),
                           prompt_tokens=usage.get("prompt_tokens"), cached_tokens=det.get("cached_tokens"),
                           completion_tokens=usage.get("completion_tokens"), reasoning_chars=reasoning,
                           finish=finish, answer=content.strip()[:80], correct=codes[ask] in content)
            except Exception as e:  # noqa: BLE001 - a failed turn is recorded, the session goes on
                row.update(error=f"{type(e).__name__}: {e}"[:200], correct=False)
                content = ""
            with lock:
                rows.append(row)
                print(json.dumps(row), flush=True)
            if t == a.turns:
                break
            slow = (t + 1) in long_at
            time.sleep(a.long_tool_s if slow else rng.uniform(lo, hi))
            n = t + 1
            ask = rng.randint(0, n)  # any tool output so far, the new one included
            msgs.append({"role": "assistant", "content": content.strip() or codes[row["ask"]]})
            msgs.append({"role": "user", "content": f"Tool output {n} starts with the code {code(n)}.\n"
                         + text(rng, int(a.turn_tokens / tpw)) + f"\n\nWhat is the code of tool output {ask}?"})
        walls[k] = round(time.time() - t_start, 1)

    t0 = time.time()
    threads = [threading.Thread(target=session, args=(k,)) for k in range(a.sessions)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = time.time() - t0
    later = [r for r in rows if r["turn"] > 0 and r.get("ttft_s") is not None]
    tt = sorted(r["ttft_s"] for r in later)
    q = lambda v, x: v[min(len(v) - 1, int(len(v) * x))] if v else None  # noqa: E731
    known = [r for r in later if r.get("prompt_tokens") and r.get("cached_tokens") is not None]
    summary = {
        "label": a.label, "sessions": a.sessions, "turns": a.turns, "wall_s": round(wall, 1),
        "session_wall_s_sum": round(sum(walls.values()), 1), "errors": sum(1 for r in rows if r.get("error")),
        "turns_done": len(later), "ttft_s_sum": round(sum(tt), 1), "ttft_s_p50": q(tt, 0.5), "ttft_s_p90": q(tt, 0.9),
        "ttft_s_max": tt[-1] if tt else None, "cold_turns": sum(1 for x in tt if x >= 4.0),
        "total_s_sum": round(sum(r["total_s"] for r in later), 1),
        "prompt_tokens": sum(r["prompt_tokens"] for r in known), "cached_tokens": sum(r["cached_tokens"] for r in known),
        "cached_share": round(sum(r["cached_tokens"] for r in known) / max(1, sum(r["prompt_tokens"] for r in known)), 4)
        if known else None,
        "final_prompt_tokens": sum(max((r.get("prompt_tokens") or 0) for r in rows if r["session"] == k)
                                   for k in range(a.sessions)),
        "correct": sum(1 for r in rows if r.get("correct")), "asked": len(rows),
        "completion_tokens": sum(r.get("completion_tokens") or 0 for r in rows),
    }
    json.dump({"what": "concurrent long sessions; see sessions_pressure.py", "args": vars(a), "summary": summary,
               "rows": sorted(rows, key=lambda r: (r["session"], r["turn"]))}, open(a.out, "w"), indent=1)
    print("SUMMARY " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
