# Score one OCR probe response: how many of the key's strings the answer contains (whitespace around "|" ignored).
# usage: score_ocr_probe.py <key.json> <name> <response.json>
import json, re, sys
key = json.load(open(sys.argv[1]))[sys.argv[2]]; r = json.load(open(sys.argv[3]))
if "choices" not in r: print("NO CHOICES:", json.dumps(r)[:300]); sys.exit(0)
c = r["choices"][0]; text = c["message"].get("content") or ""; u = r.get("usage", {})
norm = lambda s: re.sub(r"\s*\|\s*", "|", s)
flat = norm(text); hits = [k for k in key if norm(k) in flat]
print(f"read {len(hits)} of {len(key)}; prompt {u.get('prompt_tokens')} completion {u.get('completion_tokens')} {c.get('finish_reason')}; missed {[k for k in key if k not in hits][:6]}")
