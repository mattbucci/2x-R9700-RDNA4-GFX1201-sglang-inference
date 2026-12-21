#!/usr/bin/env python3
"""A screenshot question at depth: one request holding a long log text with a planted fact, a screenshot, and a
question that needs both. The image goes after the text ("end", a screenshot late in a session) or before it
("start", a screenshot the model must still read with the whole text in between).

The filler is numbered log entries; a short calibration request measures tokens per entry so the long request lands
on the target. Greedy. Passes when the answer holds the planted password and every expected screenshot string.
usage (run with -I): deep_image_probe.py --port P --image shot.png --tokens 190000 --position end --expect a,b --out r.json"""
import argparse, base64, json, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True); ap.add_argument("--image", required=True)
ap.add_argument("--tokens", type=int, required=True); ap.add_argument("--position", choices=("end", "start"), default="end")
ap.add_argument("--expect", required=True, help="comma-separated strings the screenshot answer must hold")
ap.add_argument("--depth", type=float, default=0.3); ap.add_argument("--max-tokens", type=int, default=1200)
ap.add_argument("--out", required=True); ap.add_argument("--label", default="")
a = ap.parse_args()
base = f"http://127.0.0.1:{a.port}"
PASSWORD = "CEDAR-7719"


def post(path, body, timeout=1800):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def filler(n, fact_at=None):
    out = []
    for i in range(n):
        if i == fact_at:
            out.append(f"Operator note: the maintenance password for this rack is {PASSWORD}.")
        out.append(f"Log entry {i}: sensor {i % 97} on rack {i % 13} reported value {(i * 7919) % 1000} at step {i * 3}.")
    return "\n".join(out)


model = json.loads(urllib.request.urlopen(base + "/v1/models", timeout=30).read())["data"][0]["id"]
with open(a.image, "rb") as f:
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(f.read()).decode()}}
question = ("Answer three things, one per line: (1) the maintenance password stated in the log text, "
            "(2) the Region value shown in the screenshot, (3) the text of the red banner in the screenshot.")


def request(entries, max_tokens):
    text = {"type": "text", "text": "Here is a log.\n" + filler(entries, int(entries * a.depth))}
    content = [text, image] if a.position == "end" else [image, text]
    return {"model": model, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content + [{"type": "text", "text": question}]}]}


cal = [post("/v1/chat/completions", request(n, 1))["usage"]["prompt_tokens"] for n in (200, 1200)]
per_entry = (cal[1] - cal[0]) / 1000.0; fixed = cal[0] - 200 * per_entry
entries = max(1, int((a.tokens - fixed) / per_entry))
t0 = time.time(); r = post("/v1/chat/completions", request(entries, a.max_tokens)); dt = time.time() - t0
msg = r["choices"][0]["message"]; answer = msg.get("content") or ""; reasoning = msg.get("reasoning_content") or ""
want = [PASSWORD] + [s for s in a.expect.split(",") if s]
missing = [s for s in want if s.lower() not in answer.lower()]
res = {"label": a.label, "position": a.position, "target_tokens": a.tokens, "prompt_tokens": r["usage"]["prompt_tokens"],
       "completion_tokens": r["usage"]["completion_tokens"], "seconds": round(dt, 1), "finish": r["choices"][0]["finish_reason"],
       "expected": want, "missing": missing, "answer": answer, "reasoning_chars": len(reasoning), "tokens_per_entry": round(per_entry, 2)}
with open(a.out, "w") as f:
    json.dump(res, f, indent=1)
print(f"image at {a.position}: prompt {res['prompt_tokens']} completion {res['completion_tokens']} {res['finish']} {res['seconds']} s; "
      f"expected {len(want) - len(missing)} of {len(want)} missing {missing} | answer: {answer[:300]!r}")
sys.exit(1 if missing else 0)
