"""One request at a time: an essay and a code task (greedy, 400 tokens, ignore_eos). Prints tok/s and tokens/verify."""
import json, sys, time, urllib.request
port = int(sys.argv[1]); base = f"http://127.0.0.1:{port}"
P = {"essay": "Write a long essay about the history of bridges.",
     "code": "Write a complete Python implementation of a red-black tree with insert, delete and search, with docstrings."}
out = {}
for name, text in P.items():
    for rep in range(2):
        body = {"text": f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n", "sampling_params": {"max_new_tokens": 400, "temperature": 0, "ignore_eos": True}}
        t = time.time()
        r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
        dt = time.time() - t; m = r["meta_info"]
        out.setdefault(name, []).append((round(m["completion_tokens"] / dt, 1), round(m["completion_tokens"] / max(m.get("spec_verify_ct") or 1, 1), 2)))
print("JSON", json.dumps(out))
