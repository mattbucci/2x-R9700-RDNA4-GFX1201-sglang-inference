"""T=1 single-request streams over 12 different prompts (6 prose, 6 code), 300 tokens each, ignore_eos: total tok/s
and tokens per verify per category. Prompts alternate prose/code so the policy has to follow changing acceptance."""
import json, sys, time, urllib.request
port = int(sys.argv[1]); base = f"http://127.0.0.1:{port}"
prose = ["Write an essay about the history of bridges.", "Describe a walk through an autumn forest.",
         "Explain why the Roman Empire declined.", "Write a short story about a lighthouse keeper.",
         "Discuss the ethics of zoos.", "Describe how coffee spread around the world."]
code = ["Write a Python red-black tree with insert and delete.", "Implement an LRU cache in Python with tests.",
        "Write a C function that parses a CSV line into fields.", "Implement Dijkstra's algorithm in Python with a heap.",
        "Write a Rust function that merges two sorted vectors.", "Implement a trie in Python with prefix search."]
stats = {"prose": [0, 0.0, 0], "code": [0, 0.0, 0]}
for p, c in zip(prose, code):
    for cat, text in (("prose", p), ("code", c)):
        body = {"text": f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n", "sampling_params": {"max_new_tokens": 300, "temperature": 1.0, "ignore_eos": True}}
        t = time.time()
        r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
        dt = time.time() - t; m = r["meta_info"]
        s = stats[cat]; s[0] += m["completion_tokens"]; s[1] += dt; s[2] += m.get("spec_verify_ct") or m["completion_tokens"]
print("JSON", json.dumps({k: {"tok_s": round(v[0] / v[1], 1), "tokens_per_verify": round(v[0] / v[2], 2)} for k, v in stats.items()}))
