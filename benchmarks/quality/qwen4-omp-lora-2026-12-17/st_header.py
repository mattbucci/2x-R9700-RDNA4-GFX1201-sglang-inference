"""Print the tensor index of safetensors files without loading tensors. usage: st_header.py <file>... [--grep SUBSTR]"""
import json, struct, sys
args = [a for a in sys.argv[1:] if not a.startswith("--grep=")]
pat = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--grep=")]
for path in args:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 200_000_000:
            raise SystemExit(f"{path}: header length {n} is not plausible")
        h = json.loads(f.read(n))
    for k, v in h.items():
        if k == "__metadata__":
            continue
        if not pat or any(p in k for p in pat):
            print(path.rsplit("/", 1)[-1], k, v["dtype"], v["shape"])
