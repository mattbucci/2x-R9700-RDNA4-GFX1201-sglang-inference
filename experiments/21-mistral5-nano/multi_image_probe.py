#!/usr/bin/env python3
"""Several full-page images in one request, as an agent sends when it compacts its history into page images: N pages of
rendered log text, each with its own planted code, optionally beside a long text prompt. Greedy. Passes when the
answer holds the code of every page, in page order.
usage: multi_image_probe.py --port P --images 5 --side 1456 --text-tokens 0 --out r.json   (needs Pillow)"""
import argparse, base64, io, json, random, sys, time, urllib.request
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True); ap.add_argument("--images", type=int, default=5)
ap.add_argument("--side", type=int, default=1456); ap.add_argument("--text-tokens", type=int, default=0)
ap.add_argument("--font-px", type=int, default=20); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-tokens", type=int, default=3000); ap.add_argument("--out", required=True)
a = ap.parse_args(); rng = random.Random(a.seed); base = f"http://127.0.0.1:{a.port}"


def page(i, code):
    im = Image.new("RGB", (a.side, a.side), "white"); d = ImageDraw.Draw(im); f = ImageFont.load_default(size=a.font_px)
    step = int(a.font_px * 1.3); rows = (a.side - 20) // step; at = rng.randrange(rows // 5, rows * 4 // 5)
    for r in range(rows):
        line = f"The access code of page {i + 1} is {code}." if r == at else (
            f"step {i * 100 + r}: tool read_file returned {rng.randrange(9999)} bytes from src/module_{rng.randrange(99)}.py in {rng.randrange(900)} ms")
        d.text((10, 10 + r * step), line, fill="black", font=f)
    b = io.BytesIO(); im.save(b, "PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}


codes = ["".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXY") for _ in range(4)) + f"-{rng.randrange(1000, 9999)}" for _ in range(a.images)]
content = []
if a.text_tokens:  # about 27 tokens per entry
    content.append({"type": "text", "text": "\n".join(
        f"Log entry {i}: sensor {i % 97} on rack {i % 13} reported value {(i * 7919) % 1000} at step {i * 3}." for i in range(a.text_tokens // 27))})
content += [page(i, c) for i, c in enumerate(codes)]
content.append({"type": "text", "text": "Each page image states its access code once. List the access codes in page order, one per line, nothing else."})
body = {"model": json.loads(urllib.request.urlopen(base + "/v1/models", timeout=30).read())["data"][0]["id"],
        "temperature": 0, "max_tokens": a.max_tokens, "messages": [{"role": "user", "content": content}]}
t0 = time.time()
req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
r = json.loads(urllib.request.urlopen(req, timeout=1800).read()); dt = time.time() - t0
answer = r["choices"][0]["message"].get("content") or ""; pos = [answer.find(c) for c in codes]
ok = all(p >= 0 for p in pos) and pos == sorted(pos)
res = {"images": a.images, "side": a.side, "seconds": round(dt, 1), "prompt_tokens": r["usage"]["prompt_tokens"], "finish": r["choices"][0]["finish_reason"],
       "codes": codes, "found": sum(p >= 0 for p in pos), "in_order": ok, "answer": answer}
json.dump(res, open(a.out, "w"), indent=1)
print(f"{a.images} images of {a.side} px: prompt {res['prompt_tokens']} {res['finish']} {res['seconds']} s; codes {res['found']} of {a.images}, all in order {ok}"
      + ("" if ok else f" | want {codes} | answer {answer[:300]!r}"))
sys.exit(0 if ok else 1)
