#!/usr/bin/env python3
"""Does this boot apply the candidate settings to a client that sends none (oh-my-pi)? exit 0 when it does
usage: settings_gate.py <port> <request log dir> <settings.json> [stall prompts dir]
settings.json: {"sampling": {"presence_penalty": 1.5, ...}, "think_budget": 8192}   (either part may be absent)
sampling: a chat request without sampler fields must reach the scheduler with the server's values, and a request
  that sends its own must keep them (read from the level-3 request log, the server's own record).
think_budget: the server process must run strict thinking with SGLANG_MAX_THINK_TOKENS at the budget; a chat request
  with a 150-token budget of its own must close its thought there and still answer; and a recorded stalled turn
  replayed without a budget of its own must close its thought at the server's budget."""
import datetime, glob, json, os, sys, time, urllib.request
port, logdir, settings = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))
prompts = sys.argv[4] if len(sys.argv) > 4 else None
want = settings.get("sampling") or {}; budget = settings.get("think_budget")
TE = 248069; URL = f"http://127.0.0.1:{port}"
T0 = datetime.datetime.now().isoformat()
def post(path, body, timeout=1800):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read())
def chat(ntok, content, **extra):
    body = {"model": "x", "messages": [{"role": "user", "content": content}], "max_completion_tokens": ntok, "enable_thinking": True,
            "chat_template_kwargs": {"preserve_thinking": True}, **extra}
    return post("/v1/chat/completions", body)
def events():
    for f in sorted(glob.glob(logdir + "/*"), key=os.path.getmtime)[-2:]:
        with open(f, errors="replace") as fh:
            for line in fh:
                i = line.find("{")
                if i < 0 or '"event": "request.' not in line[i:i + 200]: continue
                try: e = json.loads(line[i:])
                except ValueError: continue
                if e.get("timestamp", "") >= T0: yield e
def logged(ntok):
    """(sampling params as received, output ids) of the request this gate sent with max_new_tokens == ntok."""
    recv, fin = {}, {}
    for e in events():
        if e.get("event") == "request.received": recv[e.get("rid")] = e
        elif e.get("event") == "request.finished": fin[e.get("rid")] = e
    for rid, e in recv.items():
        sp = (e.get("obj") or {}).get("sampling_params") or {}
        if sp.get("max_new_tokens") == ntok and rid in fin:
            out = fin[rid].get("out") or {}; out = (out[-1] if out else {}) if isinstance(out, list) else out
            return sp, out.get("output_ids") or [], out.get("text") or ""
    return None, [], ""
ok = True; notes = []
def check(cond, text):
    global ok
    ok = ok and bool(cond); notes.append(("ok: " if cond else "FAIL: ") + text)
OTHER = {"presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "temperature": 0.33, "top_p": 0.5, "top_k": 7, "min_p": 0.0}
if want:
    chat(293, "Say hello in one word."); chat(291, "Say hello in one word.", **{k: OTHER[k] for k in want})
    time.sleep(3)
    sp1, _, _ = logged(293); sp2, _, _ = logged(291)
    check(sp1 is not None and all(sp1.get(k) == v for k, v in want.items()), f"a request without sampler fields got {({k: (sp1 or {}).get(k) for k in want})}, want {want}")
    check(sp2 is not None and all(sp2.get(k) == OTHER[k] for k in want), f"a request with its own values kept {({k: (sp2 or {}).get(k) for k in want})}")
if budget is not None:
    pid = None
    for d in glob.glob("/proc/[0-9]*"):
        try: cmd = open(d + "/cmdline", "rb").read().split(b"\0")
        except OSError: continue
        if b"sglang.launch_server" in cmd and b"--port" in cmd and cmd[cmd.index(b"--port") + 1] == port.encode(): pid = d.rsplit("/", 1)[1]; break
    env = dict(x.split(b"=", 1) for x in open(f"/proc/{pid}/environ", "rb").read().split(b"\0") if b"=" in x) if pid else {}
    check(pid and b"--enable-strict-thinking" in cmd, f"server pid {pid} runs with --enable-strict-thinking")
    check(env.get(b"SGLANG_MAX_THINK_TOKENS") == str(budget).encode(), f"SGLANG_MAX_THINK_TOKENS={env.get(b'SGLANG_MAX_THINK_TOKENS', b'').decode() or None} in the server's environment, want {budget}")
    r = chat(1500, "Find all positive integers n for which n^2 + 20n + 12 is a perfect square, with a full proof, then check each answer.", custom_params={"thinking_budget": 150})
    time.sleep(3); _, ids, text = logged(1500)
    tt = ids.index(TE) if TE in ids else None
    answer = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    check(tt is not None and tt <= 170 and bool(answer.strip()), f"chat request with a 150-token budget: thought closed at {tt} tokens, answer of {len(answer)} characters")
    done = False
    for f in sorted(glob.glob((prompts or "/nonexistent") + "/stall-*.json"), key=lambda f: json.load(open(f))["recorded"]["prompt_tokens"])[:3]:
        p = json.load(open(f)); obj = p["obj"]
        sp = {k: v for k, v in obj["sampling_params"].items() if v is not None}; sp["max_new_tokens"] = budget + 600
        body = {"input_ids": obj["input_ids"], "sampling_params": sp, "stream": False}
        if obj.get("require_reasoning") is not None: body["require_reasoning"] = obj["require_reasoning"]
        t0 = time.time(); r = post("/generate", body); r = r[0] if isinstance(r, list) else r
        ids = r.get("output_ids") or []; tt = ids.index(TE) if TE in ids else None
        after = (r.get("text") or "").split("</think>")[-1][:120] if tt is not None else ""
        if tt is not None and tt < budget - 16:
            notes.append(f"note: {p['name']} closed its thought by itself at {tt} tokens (under the budget), trying another"); continue
        check(tt is not None and tt <= budget + 16 and bool(after.strip()), f"{p['name']} replayed without its own budget: thought closed at {tt} tokens (budget {budget}), {r['meta_info'].get('completion_tokens')} tokens in {time.time()-t0:.0f} s, then {after!r}")
        done = True; break
    if prompts and not done: notes.append("note: no replayed turn reached the server budget (the lane's request log is the remaining check)")
for n in notes: print(n)
print(f"settings gate: {json.dumps(settings)}: {'OK' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
