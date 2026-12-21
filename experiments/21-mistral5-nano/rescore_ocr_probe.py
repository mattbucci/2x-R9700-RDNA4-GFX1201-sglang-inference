#!/usr/bin/env python3
"""Rescore the fine-detail pages of an image A/B. The job's scorer wants every code verbatim in the answer; at 14 px
and above the model reads the characters with spaces around the hyphen ("NH98 - ML 88") and deliberates about the
format until the output budget ends, so a page reads 0 of 30 with every character right. Three scores per page:
  strict   the code verbatim in the answer (the job's rule)
  answer   the code in the answer with whitespace removed
  seen     the code in the answer or the reasoning with whitespace removed
usage (run with -I): rescore_ocr_probe.py <key.json> <result dir> <arm tag> [<arm tag> ...]"""
import json, os, re, sys

key = json.load(open(sys.argv[1])); d = sys.argv[2]; arms = sys.argv[3:]
squash = lambda s: re.sub(r"\s+", "", s or "")
tot = {a: [0, 0, 0, 0] for a in arms}
print("%-20s" % "page" + "".join("  %-22s" % (a + " strict/answer/seen") for a in arms) + "  finish")
for name in sorted(key):
    line = "%-20s" % name; fins = []
    for a in arms:
        p = os.path.join(d, f"{a}-{name}.json")
        if not os.path.exists(p):
            line += "  %-22s" % "missing"; continue
        r = json.load(open(p)); ch = r["choices"][0]; m = ch["message"]
        c = m.get("content") or ""; rs = m.get("reasoning_content") or m.get("reasoning") or ""
        strict = sum(k in c for k in key[name]); ans = sum(squash(k) in squash(c) for k in key[name]); seen = sum(squash(k) in squash(c + " " + rs) for k in key[name])
        for i, v in enumerate((strict, ans, seen, len(key[name]))): tot[a][i] += v
        line += "  %-22s" % f"{strict}/{ans}/{seen} of {len(key[name])}"; fins.append(ch.get("finish_reason"))
    print(line + "  " + ",".join(map(str, fins)))
for a in arms:
    print(f"total {a}: strict {tot[a][0]}, answer {tot[a][1]}, seen {tot[a][2]} of {tot[a][3]}")
