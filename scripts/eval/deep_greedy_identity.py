#!/usr/bin/env python3
"""Greedy output identity at depth, for a change that should not move a single token (a kernel that computes
the same values another way).

Each cell is a cold (cache flushed) chat request: a slice of a natural-text corpus of about N tokens and a
question about it, temperature 0, a fixed output budget. The run saves the full reply (reasoning included) and its
sha256 per cell, with the server's actual prompt_tokens. `--compare` reads two or more runs and reports, per cell,
which are byte-identical and where the first differing character is. Read a treatment against the control only
next to a control-vs-control pair from two boots: greedy text can drift across boots of one build.

    python scripts/eval/deep_greedy_identity.py --port 23334 --lengths 32768,131072 --out arm.json
    python scripts/eval/deep_greedy_identity.py --compare control-b1.json treat-b2.json treat-b3.json control-b4.json

`--concurrent` flushes once and sends every cell at the same time, so the cells decode (and speculate) as one
batch of different lengths: the check for a change to per-request index tables. Batch composition follows arrival
timing, so read it against a control pair too.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

CORPUS = "benchmarks/quality/haystack-platypus.txt"
QUESTION = ("\n\nIn three sentences: which animal does the text above spend the most words on, and what is the last "
            "fact it gives about that animal?")


def served_model(port):
    r = requests.get(f"http://127.0.0.1:{port}/v1/models", timeout=30)
    r.raise_for_status()
    return r.json()["data"][0]["id"]


def cell(port, model, text, max_tokens, think_off, flush=True):
    if flush:
        requests.post(f"http://127.0.0.1:{port}/flush_cache", timeout=60)
    body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "temperature": 0}
    if think_off:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    t0 = time.time()
    r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body, timeout=3600)
    r.raise_for_status()
    j = r.json()
    msg = j["choices"][0]["message"]
    reply = (msg.get("reasoning_content") or msg.get("reasoning") or "") + "\n<<content>>\n" + (msg.get("content") or "")
    return {"prompt_tokens": j["usage"]["prompt_tokens"], "completion_tokens": j["usage"]["completion_tokens"],
            "finish_reason": j["choices"][0]["finish_reason"], "seconds": round(time.time() - t0, 1),
            "sha256": hashlib.sha256(reply.encode()).hexdigest(), "reply": reply}


def compare(paths):
    runs = [json.load(open(p)) for p in paths]
    keys = [c["cell"] for c in runs[0]["cells"]]
    same_all = True
    for k in keys:
        cs = [next((c for c in r["cells"] if c["cell"] == k), None) for r in runs]
        ref = cs[0]["reply"]
        marks = []
        for p, c in zip(paths, cs):
            if c is None:
                marks.append(f"{p}: missing")
                same_all = False
                continue
            if c["reply"] == ref:
                marks.append(f"{c['sha256'][:10]} same")
            else:
                same_all = False
                i = next((i for i, (x, y) in enumerate(zip(c["reply"], ref)) if x != y), min(len(ref), len(c["reply"])))
                marks.append(f"{c['sha256'][:10]} differs at char {i} of {len(ref)}")
        print(f"{k} ({cs[0]['prompt_tokens']} prompt tokens): " + " | ".join(marks))
    print("ALL IDENTICAL" if same_all else "NOT ALL IDENTICAL")
    return 0 if same_all else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--lengths", default="32768,131072", help="approximate prompt tokens per cell")
    ap.add_argument("--chars-per-token", type=float, default=3.3)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--think-off", action="store_true")
    ap.add_argument("--corpus", default=CORPUS)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs="+")
    ap.add_argument("--concurrent", action="store_true", help="send every cell at once after one flush")
    a = ap.parse_args()
    if a.compare:
        sys.exit(compare(a.compare))
    corpus = open(a.corpus, encoding="utf-8").read()
    model = served_model(a.port)
    out = {"model": model, "max_tokens": a.max_tokens, "think_off": a.think_off, "corpus": a.corpus,
           "concurrent": a.concurrent, "cells": []}
    if a.concurrent:
        lengths = [int(x) for x in a.lengths.split(",")]
        requests.post(f"http://127.0.0.1:{a.port}/flush_cache", timeout=60)
        with ThreadPoolExecutor(len(lengths)) as pool:
            cells = list(pool.map(lambda n: cell(a.port, model, corpus[: int(n * a.chars_per_token)] + QUESTION,
                                                 a.max_tokens, a.think_off, flush=False), lengths))
        for n, c in zip(lengths, cells):
            c["cell"] = f"{n}"
            out["cells"].append(c)
            print(f"{n}: {c['prompt_tokens']} prompt tokens, {c['completion_tokens']} out, {c['finish_reason']}, "
                  f"{c['seconds']} s, {c['sha256'][:10]}", flush=True)
        if a.out:
            with open(a.out, "w") as f:
                json.dump(out, f, indent=1)
        return
    for n in (int(x) for x in a.lengths.split(",")):
        text = corpus[: int(n * a.chars_per_token)] + QUESTION
        c = cell(a.port, model, text, a.max_tokens, a.think_off)
        c["cell"] = f"{n}"
        out["cells"].append(c)
        print(f"{n}: {c['prompt_tokens']} prompt tokens, {c['completion_tokens']} out, {c['finish_reason']}, "
              f"{c['seconds']} s, {c['sha256'][:10]}", flush=True)
        if a.out:
            with open(a.out, "w") as f:
                json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
