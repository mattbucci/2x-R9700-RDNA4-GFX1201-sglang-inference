#!/usr/bin/env python3
"""Send one prompt longer than the served context and record the 400 the server answers (issue 75).
usage: overflow_probe.py <port> <out.json> <dir holding test_context_overflow_wording.py> [words]"""
import json, sys, urllib.request, urllib.error
port, out, tdir = int(sys.argv[1]), sys.argv[2], sys.argv[3]
words = int(sys.argv[4]) if len(sys.argv) > 4 else 330000
sys.path.insert(0, tdir)
from test_context_overflow_wording import is_overflow
base = f"http://127.0.0.1:{port}"
model = json.load(urllib.request.urlopen(base + "/v1/models", timeout=30))["data"][0]["id"]
def chat(content, max_tokens=8):
    req = urllib.request.Request(base + "/v1/chat/completions", method="POST", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0}).encode())
    try:
        r = urllib.request.urlopen(req, timeout=600); body = json.load(r)
        return {"status": r.status, "prompt_tokens": body.get("usage", {}).get("prompt_tokens"), "finish_reason": body["choices"][0].get("finish_reason")}
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        try: msg = json.loads(text).get("message") or json.loads(text).get("error", {}).get("message") or text
        except Exception: msg = text
        return {"status": e.code, "message": msg, "reads_as_overflow_to_omp": is_overflow(msg)}
R = {"model": model.split("/")[-1], "short_request": chat("Say hi."), "over_context_request": chat("alpha " * words)}
R["over_context_request"]["words_sent"] = words
json.dump(R, open(out, "w"), indent=1); print(json.dumps(R)[:900])
o = R["over_context_request"]
sys.exit(0 if (o["status"] == 400 and o.get("reads_as_overflow_to_omp") and R["short_request"]["status"] == 200) else 1)
