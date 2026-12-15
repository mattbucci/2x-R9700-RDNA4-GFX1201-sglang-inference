#!/usr/bin/env python3
"""Pick the turns where thinking stalled (and control turns) from a level-3 SGLang request log, with exact token ids.
usage: extract_stalls.py <request log dir> <out dir> [--stalls 30] [--controls 12] [--edits 8] [--min-think-tokens 8000]
           [--per-session 2] [--max-prompt 150000] [--seed 1]
A stall is a finished chat turn whose thought ran to --min-think-tokens or more (or to the output limit unclosed).
A control is a turn that closed its thought within 1,500 tokens and called a tool. An edit is a control whose call
is `edit` or `write` with at least 500 characters after the thought (the turns where a sampler setting that distorts
copied code would do damage). At most --per-session of each kind per agent session (sessions are told apart by the
work tree named in the prompt). Writes one JSON per turn: the server's own request object (token ids, sampling
parameters), the decoded prompt, and what the recorded turn did."""
import glob, hashlib, json, os, random, re, sys
argv = sys.argv[1:]; opt = {}
for k in ("--stalls", "--controls", "--edits", "--min-think-tokens", "--per-session", "--max-prompt", "--seed"):
    if k in argv:
        i = argv.index(k); opt[k] = int(argv[i + 1]); del argv[i:i + 2]
logdir, outdir = argv[0], argv[1]
NS, NC, MINT, PER, MAXP = opt.get("--stalls", 30), opt.get("--controls", 12), opt.get("--min-think-tokens", 8000), opt.get("--per-session", 2), opt.get("--max-prompt", 150000)
NE = opt.get("--edits", 8)
rng = random.Random(opt.get("--seed", 1))
def events(want):
    for f in sorted(glob.glob(logdir + "/*"), key=os.path.getmtime):
        with open(f, errors="replace") as fh:
            for line in fh:
                i = line.find("{")
                if i < 0 or ('"event": "%s"' % want) not in line[i:i + 200]: continue
                try: yield json.loads(line[i:])
                except ValueError: continue
def out_of(e):
    out = e.get("out") or {}
    return (out[-1] if out else {}) if isinstance(out, list) else out
def shape(text, ctoks):
    """think share of the output by characters, whether the thought closed, whether a tool call follows."""
    j = text.find("</think>")
    closed = j >= 0
    think = text[:j] if closed else text
    after = text[j + 8:] if closed else ""
    share = len(think) / max(1, len(text))
    f = re.search(r"<tool_call>\s*<function=([^>\s]+)>", after)
    return dict(closed=closed, think_chars=len(think), think_tokens=int(round(ctoks * share)), tool_call="<tool_call>" in after,
                tool=f.group(1) if f else None, after_chars=len(after))
turns = []
for e in events("request.finished"):
    o = e.get("obj") or {}; out = out_of(e); meta = out.get("meta_info") or {}
    sp = o.get("sampling_params") or {}
    if (sp.get("max_new_tokens") or 0) < 2000: continue          # probes, gates
    text = out.get("text") or ""; ct = meta.get("completion_tokens") or 0; pt = meta.get("prompt_tokens") or 0
    fr = meta.get("finish_reason"); fr = fr.get("type") if isinstance(fr, dict) else fr
    m = re.search(r"/work/repo-([0-9a-f]{6,})", o.get("text") or "")
    s = shape(text, ct)
    if isinstance(meta.get("reasoning_tokens"), int) and s["closed"]: s["think_tokens"] = meta["reasoning_tokens"]   # the server's own count
    turns.append(dict(rid=e.get("rid"), tree=m.group(1) if m else None, prompt_tokens=pt, completion_tokens=ct, finish=fr, cached=meta.get("cached_tokens"),
                      e2e_s=meta.get("e2e_latency"), ts=e.get("timestamp"), **s))
print(f"finished chat turns: {len(turns)} from {len({t['tree'] for t in turns})} sessions")
def is_stall(t): return t["think_tokens"] >= MINT or (not t["closed"] and t["finish"] == "length")
def is_control(t): return t["closed"] and t["tool_call"] and t["think_tokens"] <= 1500 and t["completion_tokens"] <= 2500
def is_edit(t): return t["closed"] and t["tool"] in ("edit", "write") and t["think_tokens"] <= 2000 and t["completion_tokens"] <= 4000 and t["after_chars"] >= 500
stalls = [t for t in turns if is_stall(t) and t["prompt_tokens"] <= MAXP]
edits = [t for t in turns if is_edit(t) and 20000 <= t["prompt_tokens"] <= MAXP]
ctrl = [t for t in turns if is_control(t) and not is_edit(t) and 20000 <= t["prompt_tokens"] <= MAXP]
print(f"stalled turns: {len(stalls)} in {len({t['tree'] for t in stalls})} sessions (unclosed at the limit: {sum(not t['closed'] for t in stalls)}); control candidates: {len(ctrl)}; edit candidates: {len(edits)}")
def pick(pool, n):
    """Round-robin over sessions in random order, a random turn of the session each round, at most PER per session."""
    by = {}
    for t in pool: by.setdefault(t["tree"], []).append(t)
    keys = sorted(by, key=str); rng.shuffle(keys)
    for k in keys: rng.shuffle(by[k])
    chosen = []
    for rnd in range(PER):
        for k in keys:
            if len(by[k]) > rnd and len(chosen) < n: chosen.append(by[k][rnd])
    return chosen
S, C, E = pick(stalls, NS), pick(ctrl, NC), pick(edits, NE)
want = {t["rid"]: ("stall", t) for t in S}; want.update({t["rid"]: ("control", t) for t in C}); want.update({t["rid"]: ("edit", t) for t in E})
ptext = {}                                    # decoded prompts of the chosen turns (the finished event carries them)
for e in events("request.finished"):
    if e.get("rid") in want: ptext[e["rid"]] = (e.get("obj") or {}).get("text") or ""
os.makedirs(outdir, exist_ok=True); n = 0; index = []
for e in events("request.received"):
    rid = e.get("rid")
    if rid not in want: continue
    kind, t = want[rid]; o = e.get("obj") or {}
    ids = o.get("input_ids")
    if not (isinstance(ids, list) and ids and all(isinstance(x, int) for x in ids)) or len(ids) != t["prompt_tokens"]:
        print("skip (ids missing or count differs):", rid, len(ids) if isinstance(ids, list) else None, t["prompt_tokens"]); continue
    name = f"{kind}-{hashlib.sha1(rid.encode()).hexdigest()[:10]}"
    json.dump(dict(name=name, kind=kind, recorded=t, obj=o, prompt_text=ptext.get(rid) or o.get("text") or ""), open(f"{outdir}/{name}.json", "w"))
    index.append(dict(name=name, kind=kind, **{k: t[k] for k in ("tree", "prompt_tokens", "completion_tokens", "think_tokens", "closed", "tool_call", "tool", "finish")})); n += 1
json.dump(dict(turns=len(turns), stalled=len(stalls), stall_sessions=len({t['tree'] for t in stalls}), prompts=index,
               all_turns=[{k: t[k] for k in ("tree", "prompt_tokens", "completion_tokens", "think_tokens", "closed", "tool_call", "tool", "finish", "e2e_s", "ts")} for t in turns]),
          open(f"{outdir}/index.json", "w"), indent=1)
print(f"wrote {n} prompts to {outdir}: {sum(x['kind']=='stall' for x in index)} stalls, {sum(x['kind']=='control' for x in index)} controls, {sum(x['kind']=='edit' for x in index)} edits; "
      f"stall prompt tokens {sorted(x['prompt_tokens'] for x in index if x['kind']=='stall')}")
