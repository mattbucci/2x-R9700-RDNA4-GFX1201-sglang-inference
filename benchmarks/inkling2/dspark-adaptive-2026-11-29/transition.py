"""Draft state across a no-draft stretch: one long greedy request decodes alone (control), then again next to 7 short
ones (its first ~60 tokens run at batch 8, i.e. in the no-draft tier) and finishes alone. Prints tokens per verify
for the long request; a stale draft context after the stretch shows as accept collapse in its solo tail."""
import json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
port = int(sys.argv[1]); base = f"http://127.0.0.1:{port}"
LONG = "Explain in detail how a hash map handles collisions, with examples in Python."
def gen(text, n):
    body = {"text": text, "sampling_params": {"max_new_tokens": n, "temperature": 0, "ignore_eos": True}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
    m = r["meta_info"]
    return m["completion_tokens"], m.get("spec_verify_ct"), r["text"][:80].replace("\n", " ")
c = gen(LONG, 400); print("control alone", c, "tokens/verify %.2f" % (c[0] / c[1]), flush=True)
shorts = [f"List three facts about the number {i}." for i in range(7)]
with ThreadPoolExecutor(8) as ex:
    fl = ex.submit(gen, LONG, 400); fs = [ex.submit(gen, s, 60) for s in shorts]
    t = fl.result(); [f.result() for f in fs]
solo_verifies = t[1] - 60
print("trial", t, "verifies %d, of which ~60 at width 1 -> solo tail %d tokens / %d verifies = %.2f" % (t[1], 340, solo_verifies, 340 / max(solo_verifies, 1)), flush=True)
print("JSON", json.dumps({"control_tokens_per_verify": c[0] / c[1], "trial_verify_ct": t[1], "trial_solo_tokens_per_verify": 340 / max(solo_verifies, 1), "control_text": c[2], "trial_text": t[2]}))
