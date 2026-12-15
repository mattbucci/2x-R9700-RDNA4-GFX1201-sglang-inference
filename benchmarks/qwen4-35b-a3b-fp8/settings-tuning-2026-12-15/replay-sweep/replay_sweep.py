#!/usr/bin/env python3
"""Replay recorded agent turns (exact token ids) under several sampler / thinking settings and score each sample.
usage: replay_sweep.py <port> <prompts dir> <arms.json> <out.jsonl> [--samples 3] [--control-samples 2]
           [--concurrency 8] [--max-new 20000] [--control-max-new 4000] [--edit-max-new 6000] [--limit N]
           [--kinds stall,control,edit]
arms.json: [{"name": "base"}, {"name": "pp1.5", "sampling": {"presence_penalty": 1.5}},
            {"name": "b8k", "request": {"max_thinking_tokens": 8192}, "max_new": 13000}, ...]
An arm's "max_new" caps the new tokens of its stalled-turn samples below --max-new (a thought still open at 12,000
tokens is a stall whatever follows; budget arms need the budget plus room for the answer).
Each prompt (extract_stalls.py) is the server's own request object of a recorded turn. Per prompt: one 1-token
request warms the prefix, a second checks that it is served from cache, then every arm x sample runs through the
native /generate endpoint in random order, --concurrency at a time, with the recorded sampling parameters and the
arm's overrides. Resumable: finished (prompt, arm, sample) rows in the output are skipped."""
import argparse, glob, json, os, random, re, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser()
ap.add_argument("port"); ap.add_argument("prompts"); ap.add_argument("arms"); ap.add_argument("out")
ap.add_argument("--samples", type=int, default=3); ap.add_argument("--control-samples", type=int, default=2)
ap.add_argument("--concurrency", type=int, default=8); ap.add_argument("--max-new", type=int, default=20000)
ap.add_argument("--control-max-new", type=int, default=4000); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--kinds", default="stall,control,edit"); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--edit-max-new", type=int, default=6000)
ap.add_argument("--timeout", type=float, default=2400)
a = ap.parse_args()
URL = f"http://127.0.0.1:{a.port}"
PASS = ("require_reasoning",)          # request-level fields of the recorded object that shape generation
NARR = re.compile(r"(let me|i'?ll|i will|i should|i need to|i'?m going to) (just |now |actually |really )*(do|make|proceed|implement|write|apply|run|output|call)\b|making the (tool )?call|here goes|here it is|stuck in a loop|i keep (saying|going)|stop deliberating|(outputting|making) (it|the call) now", re.I)
CJK = re.compile(r"[㐀-鿿]")
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")
def copy_fidelity(after, prompt_idents, prompt_text):
    """How much of the tool call is copied from the prompt: share of its identifiers the prompt never shows, and
    whether an edit's `[path#tag]` header appears in the prompt verbatim (None when the call has no such header)."""
    m = re.search(r"<tool_call>(.*?)(</tool_call>|$)", after, re.S)
    if not m or prompt_idents is None: return dict(idents=0, novel_idents=0, header_ok=None)
    ids = IDENT.findall(m.group(1))
    h = re.search(r"<parameter=input>\s*(\[[^\]\n]+\])", m.group(1))
    return dict(idents=len(ids), novel_idents=sum(x not in prompt_idents for x in ids), header_ok=(h.group(1) in prompt_text) if h else None)
lock = threading.Lock()
def post(path, body, timeout):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())
def one(x):
    return x[0] if isinstance(x, list) else x
def gen(obj, sampling, request_extra, max_new, timeout=None):
    sp = {k: v for k, v in (obj.get("sampling_params") or {}).items() if v is not None}
    sp.update(sampling or {}); sp["max_new_tokens"] = min(int(sp.get("max_new_tokens") or max_new), max_new)
    body = {"input_ids": obj["input_ids"], "sampling_params": sp, "stream": False}
    for k in PASS:
        if obj.get(k) is not None: body[k] = obj[k]
    body.update(request_extra or {})
    t0 = time.time(); r = one(post("/generate", body, timeout or a.timeout)); return r, time.time() - t0
def dup_share(text, n=12):
    w = text.split()
    sh = [" ".join(w[i:i + n]) for i in range(0, max(0, len(w) - n))]
    return round(1 - len(set(sh)) / len(sh), 4) if sh else 0.0
def score(text, meta, out_ids, think_end):
    j = text.find("</think>"); closed = j >= 0
    think = text[:j] if closed else text; after = text[j + 8:] if closed else ""
    ct = meta.get("completion_tokens") or 0
    if closed and think_end is not None and out_ids and think_end in out_ids: tt = out_ids.index(think_end)
    else: tt = int(round(ct * len(think) / max(1, len(text)))) if text else 0
    m = re.search(r"<tool_call>(.*?)(</tool_call>|$)", after, re.S)
    name = None
    if m:
        f = re.search(r"<function=([^>\s]+)>", m.group(1)) or re.search(r'"name"\s*:\s*"([^"]+)"', m.group(1))
        name = f.group(1) if f else "?"
    fr = meta.get("finish_reason"); fr = fr.get("type") if isinstance(fr, dict) else fr
    return dict(closed=closed, think_tokens=tt, think_chars=len(think), answer_chars=len(after.strip()), tool=name, tool_complete=bool(m and m.group(2)),
                narration=len(NARR.findall(think)), dup=dup_share(think), cjk=len(CJK.findall(text)), finish=fr, completion_tokens=ct,
                prompt_tokens=meta.get("prompt_tokens"), cached_tokens=meta.get("cached_tokens"),
                think_head=think[:160], think_tail=think[-400:], after_head=after[:300])
def think_end_id():
    for body in ({"text": "</think>", "add_special_tokens": False}, {"prompt": "</think>", "add_special_tokens": False}):
        try:
            r = post("/tokenize", body, 30); ids = r.get("tokens") or r.get("input_ids") or r.get("token_ids")
            if isinstance(ids, list) and ids and isinstance(ids[0], list): ids = ids[0]
            if isinstance(ids, list) and len(ids) == 1: return ids[0]
        except Exception:
            pass
    return 248069          # Qwen4's </think> (seen in the request log)
arms = json.load(open(a.arms)); kinds = set(a.kinds.split(","))
files = sorted(glob.glob(a.prompts + "/stall-*.json")) + sorted(glob.glob(a.prompts + "/control-*.json")) + sorted(glob.glob(a.prompts + "/edit-*.json"))
prompts = [json.load(open(f)) for f in files]; prompts = [p for p in prompts if p["kind"] in kinds]
rng = random.Random(a.seed); rng.shuffle(prompts)
stalls = [p for p in prompts if p["kind"] == "stall"]; ctrls = [p for p in prompts if p["kind"] != "stall"]
if a.limit: stalls, ctrls = stalls[:a.limit], ctrls[:max(1, a.limit // 3)]
order = []
while stalls or ctrls:                       # controls spread through the run
    order += stalls[:3]; stalls = stalls[3:]
    if ctrls: order.append(ctrls.pop(0))
done = set()
if os.path.exists(a.out):
    for line in open(a.out):
        try: r = json.loads(line)
        except ValueError: continue
        if not r.get("error"): done.add((r["prompt"], r["arm"], r["k"]))
TE = think_end_id()
print(f"prompts {len(order)} | arms {[x['name'] for x in arms]} | think-end id {TE} | {len(done)} rows already done", flush=True)
fout = open(a.out, "a")
def emit(row):
    with lock:
        fout.write(json.dumps(row) + "\n"); fout.flush()
t_start = time.time()
for pi, p in enumerate(order):
    obj, name, kind = p["obj"], p["name"], p["kind"]
    K = a.samples if kind == "stall" else a.control_samples
    max_new = a.max_new if kind == "stall" else a.edit_max_new if kind == "edit" else a.control_max_new
    ptxt = p.get("prompt_text") or ""; pid = set(IDENT.findall(ptxt)) if ptxt else None
    rec_tool = (p.get("recorded") or {}).get("tool")
    jobs = [(arm, k) for arm in arms for k in range(K) if (name, arm["name"], k) not in done]
    if not jobs: continue
    try:
        r1, s1 = gen(obj, {"temperature": 0}, None, 1); r2, s2 = gen(obj, {"temperature": 0}, None, 1)
        pt = r2["meta_info"].get("prompt_tokens"); cached = r2["meta_info"].get("cached_tokens") or 0
    except Exception as e:
        print(f"[{pi+1}/{len(order)}] {name}: warm-up failed: {str(e)[:200]}", flush=True); continue
    conc = a.concurrency if cached >= 0.5 * (pt or 1) else 2
    print(f"[{pi+1}/{len(order)}] {name} {kind}: {pt} prompt tokens (recorded {p['recorded']['prompt_tokens']}), prefill {s1:.0f} s, second request {cached} cached in {s2:.1f} s, "
          f"{len(jobs)} samples at {conc} | elapsed {(time.time()-t_start)/60:.0f} min", flush=True)
    rng.shuffle(jobs)
    def run(job, obj=obj, name=name, kind=kind, max_new=max_new, ptxt=ptxt, pid=pid, rec_tool=rec_tool):
        arm, k = job
        row = dict(prompt=name, kind=kind, arm=arm["name"], k=k, rec_tool=rec_tool)
        try:
            cap = min(int(arm.get("max_new") or max_new), max_new) if kind == "stall" else max_new      # an arm may cap stalled turns lower
            r, secs = gen(obj, arm.get("sampling"), arm.get("request"), cap)
            text = r.get("text") or ""; j = text.find("</think>"); row["max_new"] = cap
            row.update(score(text, r.get("meta_info") or {}, r.get("output_ids"), TE), seconds=round(secs, 1))
            row.update(copy_fidelity(text[j + 8:] if j >= 0 else "", pid, ptxt))
        except Exception as e:
            body = ""
            try: body = e.read().decode()[:300]
            except Exception: pass
            row.update(error=(str(e) + " " + body)[:400])
        emit(row)
    with ThreadPoolExecutor(conc) as ex: list(ex.map(run, jobs))
print(f"SWEEP DONE in {(time.time()-t_start)/60:.0f} min", flush=True)
