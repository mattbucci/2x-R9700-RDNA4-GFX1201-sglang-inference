#!/usr/bin/env python3
"""Issue 53 summary: decode rate per depth on the graph, eager, graph boots of each preset, capabilities and the long
generation. usage: graph_ab_summary.py <out dir> <summary.json> <preset> [<preset> ...]"""
import json, re, sys
d, outp, presets = sys.argv[1], sys.argv[2], sys.argv[3:]
def load(p):
    try: return json.load(open(p))
    except (OSError, ValueError): return None
res = {}
for pr in presets:
    arms = {a: load(f"{d}/{pr}-{a}-decode.json") for a in ("g1", "e2", "g3")}
    lg = {a: load(f"{d}/{pr}-{a}-longgen.json") for a in arms}
    caps = {}
    for a in arms:
        try: t = open(f"{d}/{pr}-{a}-cap.log", errors="replace").read()
        except OSError: t = ""
        m = re.search(r"(\d+)/(\d+) passed", t) or re.search(r"(\d+) of (\d+) passed", t)
        caps[a] = m.group(0) if m else ("no log" if not t else "see log")
    print(f"\n== {pr}: capabilities {caps}")
    rows = []
    ctxs = [p["context"] for p in (arms["e2"] or arms["g1"] or {"points": []})["points"]]
    for i, c in enumerate(ctxs):
        v = {a: (arms[a]["points"][i] if arms[a] and i < len(arms[a]["points"]) else None) for a in arms}
        tps = {a: (v[a]["median_tps"] if v[a] else None) for a in arms}
        g = [x for x in (tps["g1"], tps["g3"]) if x]
        gain = (sum(g) / len(g) / tps["e2"] - 1) if g and tps["e2"] else None
        sha = {a: (v[a]["runs_text_sha"][0] if v[a] else None) for a in arms}
        rows.append(dict(context=c, input_len=(v["e2"] or v["g1"] or {}).get("input_len"), tok_s=tps, graph_gain=round(gain, 3) if gain is not None else None,
                         same_text_g1_g3=sha["g1"] == sha["g3"] if sha["g1"] and sha["g3"] else None, same_text_graph_eager=sha["g1"] == sha["e2"] if sha["g1"] and sha["e2"] else None))
        print(f"  input {rows[-1]['input_len']}: graph {tps['g1']} / eager {tps['e2']} / graph {tps['g3']} tok/s, graph gain "
              f"{'%+.1f %%' % (100 * gain) if gain is not None else '-'}, same text graph boots {rows[-1]['same_text_g1_g3']}, graph vs eager {rows[-1]['same_text_graph_eager']}")
    L = {}
    for a in arms:
        if lg[a]:
            L[a] = {k: lg[a][k] for k in ("completion_tokens", "tok_s", "finish", "unique_4gram_ratio", "longest_repeated_line_run", "non_ascii_share")}
    if lg["g1"] and lg["e2"]:
        x, y = lg["g1"]["text"], lg["e2"]["text"]; n = 0
        while n < min(len(x), len(y)) and x[n] == y[n]: n += 1
        L["common_prefix_chars_graph_eager"] = n
    print(f"  long generation: {L}")
    res[pr] = dict(capabilities=caps, decode=rows, long_generation=L)
json.dump(res, open(outp, "w"), indent=1)
