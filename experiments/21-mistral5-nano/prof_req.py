#!/usr/bin/env python3
"""prof_req.py <port> <ctx> <max_tokens>: prefill a decode_ab-style prompt (max_tokens=1), then profile one decode-only
request on the cached prefix between /start_profile and /stop_profile. Prints prompt tokens and decode tok/s."""
import os, sys, time
sys.path.insert(0, sys.argv[4])
import measure_decode_curve as mdc
import requests
port, ctx, mt = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
KEY = os.environ.get("PROF_ADMIN_KEY", "")
HDR = {"Authorization": "Bearer " + KEY} if KEY else {}
MODE = os.environ.get("PROF_MODE", "decode")
base = f"http://127.0.0.1:{port}"
model = requests.get(base + "/v1/models", timeout=30).json()["data"][0]["id"]
body = {"model": model, "messages": [{"role": "user", "content": mdc.build_prompt(ctx)}], "max_tokens": 1, "temperature": 0}
r = requests.post(base + "/v1/chat/completions", json=body, timeout=3600).json()
pt = r["usage"]["prompt_tokens"]
body["max_tokens"] = 16
requests.post(base + "/v1/chat/completions", json=body, timeout=3600)
if MODE == "prefill":
    # extend the cached prompt by about 2,000 tokens: the profile covers two prefill chunks at this depth
    body["messages"][0]["content"] = mdc.build_prompt(ctx)[:-70] + " The quick brown fox jumps over the lazy dog." * 200
    mt = 1
rs = requests.post(base + "/start_profile", json={"output_dir": os.environ["PROF_DIR"], "activities": ["CPU", "GPU"]}, headers=HDR, timeout=120)
body["max_tokens"] = mt
t0 = time.perf_counter()
r = requests.post(base + "/v1/chat/completions", json=body, timeout=3600).json()
dt = time.perf_counter() - t0
re = requests.post(base + "/stop_profile", headers=HDR, timeout=600)
print(f"profile start={rs.status_code} stop={re.status_code} mode={MODE} prompt_tokens={r['usage']['prompt_tokens']} cached={r['usage'].get('prompt_tokens_details')}", end=" ")
print(f"prompt_tokens={pt} completion={r['usage']['completion_tokens']} wall={dt:.2f}s ({r['usage']['completion_tokens']/dt:.1f} tok/s under profiler)")
