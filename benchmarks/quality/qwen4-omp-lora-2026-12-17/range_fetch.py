"""Fetch one tensor of a Hub safetensors repo by HTTP range and compare it with a local checkpoint's tensor.
usage: range_fetch.py <repo> <key> <local_dir> <out_dir>"""
import json, os, struct, sys, urllib.request
repo, key, local, out = sys.argv[1:5]
UA = {"User-Agent": "curl"}
def get(url, rng=None):
    h = dict(UA)
    if rng: h["Range"] = "bytes=%d-%d" % rng
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120).read()
tree = json.loads(get(f"https://huggingface.co/api/models/{repo}/tree/main"))
files = sorted(f["path"] for f in tree if f["path"].endswith(".safetensors"))
print(repo, len(files), "shards; revision listing ok")
found = None
for f in reversed(files):
    url = f"https://huggingface.co/{repo}/resolve/main/{f}"
    n = struct.unpack("<Q", get(url, (0, 7)))[0]
    if n > 50_000_000: raise SystemExit("implausible header")
    h = json.loads(get(url, (8, 8 + n - 1)))
    if key in h:
        found = (f, url, n, h[key]); break
if not found: raise SystemExit("key not found in any shard")
f, url, n, meta = found
a, b = meta["data_offsets"]
remote = get(url, (8 + n + a, 8 + n + b - 1))
open(os.path.join(out, "tensor.bin"), "wb").write(remote)
for name in sorted(os.listdir(local)):
    if not name.endswith(".safetensors"): continue
    p = os.path.join(local, name)
    with open(p, "rb") as fh:
        ln = struct.unpack("<Q", fh.read(8))[0]; lh = json.loads(fh.read(ln))
        if key in lh:
            la, lb = lh[key]["data_offsets"]; fh.seek(8 + ln + la); loc = fh.read(lb - la)
            print(key, "| upstream", f, meta["dtype"], meta["shape"], "| local", name, lh[key]["dtype"], lh[key]["shape"], "| identical bytes:", loc == remote)
            break
