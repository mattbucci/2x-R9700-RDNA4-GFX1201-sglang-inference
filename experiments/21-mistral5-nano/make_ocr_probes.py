# Image probes for fine detail: rendered pages whose content is random, so an answer is right only if it was read.
#   grid_*   30 random codes (AB12-CD34) in a 5 x 6 grid at one font size, dark on light or light on dark
#   table_*  a mock service table (service, region, p95 ms, status), 8 rows
# Writes <out>/<name>.png, <out>/<name>.json (chat completion request, greedy) and <out>/key.json
# (name -> the strings a correct answer contains). Seeded: the same pages every run.
# usage: make_ocr_probes.py <out dir> [model name]
import base64, io, json, os, random, sys
from PIL import Image, ImageDraw, ImageFont

out = sys.argv[1]; model = sys.argv[2] if len(sys.argv) > 2 else "nemochonk-nano"
os.makedirs(out, exist_ok=True)
MONO = "/usr/share/fonts/noto/NotoSansMono-Regular.ttf"; SANS = "/usr/share/fonts/noto/NotoSans-Regular.ttf"
rng = random.Random(20261221)
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"; DIGITS = "23456789"  # no I/O/0/1: a wrong read is a wrong read, not a lookalike
def code(): return "".join(rng.choice(LETTERS) for _ in range(2)) + "".join(rng.choice(DIGITS) for _ in range(2)) + "-" + "".join(rng.choice(LETTERS) for _ in range(2)) + "".join(rng.choice(DIGITS) for _ in range(2))
key = {}
def save(name, im, question, expect, max_tokens=700):
    im.save(os.path.join(out, name + ".png"))
    buf = io.BytesIO(); im.save(buf, format="PNG")
    req = {"model": model, "max_tokens": max_tokens, "temperature": 0,
           "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}},
                                                     {"type": "text", "text": question}]}]}
    json.dump(req, open(os.path.join(out, name + ".json"), "w")); key[name] = expect

def grid(name, size, px, dark=False, cols=5, rows=6):
    w, h = size; bg, fg, rule = ((24, 26, 31), (228, 230, 235), (60, 64, 72)) if dark else ((255, 255, 255), (20, 20, 20), (210, 210, 210))
    im = Image.new("RGB", size, bg); d = ImageDraw.Draw(im); font = ImageFont.truetype(MONO, px)
    codes = [code() for _ in range(cols * rows)]
    for i, c in enumerate(codes):
        r, k = divmod(i, cols)
        x = 40 + k * (w - 80) // cols; y = 50 + r * (h - 100) // rows
        d.text((x, y), c, font=font, fill=fg)
        if k == 0 and r: d.line([(30, y - 14), (w - 30, y - 14)], fill=rule, width=1)
    save(name, im, f"The image shows {cols * rows} codes in a grid of {rows} rows and {cols} columns. Transcribe every code exactly, row by row, one row per line, codes separated by spaces. Output only the codes.", codes)

def table(name, size, px):
    w, h = size; im = Image.new("RGB", size, (250, 250, 252)); d = ImageDraw.Draw(im)
    font = ImageFont.truetype(SANS, px); bold = ImageFont.truetype(SANS, px + 2)
    services = rng.sample(["billing-api", "auth-gateway", "search-indexer", "media-resize", "ledger-sync", "notify-push", "geo-lookup", "cart-service", "audit-log", "rate-limiter", "thumb-cache", "invoice-pdf"], 8)
    regions = ["eu-west-3", "us-east-2", "ap-south-1", "sa-east-1", "eu-north-1", "us-west-4"]; states = ["healthy", "degraded", "paused", "failing"]
    xs = [40, int(w * 0.36), int(w * 0.58), int(w * 0.78)]; step = max(px + 14, (h - 140) // 9)
    d.text((40, 30), "Services: latency by region", font=bold, fill=(30, 30, 40))
    for x, head in zip(xs, ("Service", "Region", "p95 ms", "Status")): d.text((x, 80), head, font=bold, fill=(70, 70, 90))
    d.line([(30, 80 + step - 8), (w - 30, 80 + step - 8)], fill=(180, 180, 190), width=1)
    expect = []
    for i, s in enumerate(services):
        y = 80 + (i + 1) * step; region = rng.choice(regions); p95 = rng.randint(1000, 9899); state = rng.choice(states)
        colour = {"healthy": (20, 120, 60), "degraded": (170, 110, 0), "paused": (90, 90, 100), "failing": (180, 30, 30)}[state]
        for x, text, fill in zip(xs, (s, region, str(p95), state), ((30, 30, 40), (30, 30, 40), (30, 30, 40), colour)): d.text((x, y), text, font=font, fill=fill)
        expect.append(f"{s} | {region} | {p95} | {state}")
    save(name, im, "The image shows a table of services. Transcribe every data row exactly as: service | region | p95 ms | status, one row per line, in the order shown. Output only the rows.", expect)

for page in ("a", "b"):  # two pages of each kind, other content
    grid(f"grid_18px_{page}", (1280, 800), 18); grid(f"grid_14px_{page}", (1280, 800), 14); grid(f"grid_12px_{page}", (1280, 800), 12); grid(f"grid_10px_{page}", (1280, 800), 10)
    grid(f"grid_12px_dark_{page}", (1280, 800), 12, dark=True); grid(f"grid_14px_1080p_{page}", (1920, 1080), 14)
    table(f"table_14px_{page}", (1280, 800), 14); table(f"table_11px_{page}", (1024, 640), 11)
json.dump(key, open(os.path.join(out, "key.json"), "w"), indent=1)
print("probes:", ", ".join(f"{k} ({len(v)} strings)" for k, v in key.items()))
