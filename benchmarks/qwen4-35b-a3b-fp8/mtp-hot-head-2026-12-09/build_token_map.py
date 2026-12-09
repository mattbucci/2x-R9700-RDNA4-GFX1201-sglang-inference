#!/usr/bin/env python3
"""Build a draft token map (--speculative-token-map) laid out for a vocabulary-sharded lm_head.

    build_token_map.py <rank.json> <tokenizer.json> <out.pt> --vocab-size 248320 --shards 2 --per-shard 16384

rank.json holds {"rank": [token ids, most frequent first], "counts": [...]} (hot_vocab_coverage.py). The map has one
block of `per-shard` ids per vocabulary shard, in shard order: each block lists the shard's most frequent ids, then
the tokenizer's added (special) tokens of that shard, then the shard's lowest unlisted ids as filler. Prints the share
of counted tokens the map covers. The .pt file is a plain list of ints (torch.load(weights_only=True)).
"""
import argparse, json, sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument("rank"); ap.add_argument("tokenizer"); ap.add_argument("out")
ap.add_argument("--vocab-size", type=int, required=True)
ap.add_argument("--shards", type=int, default=2)
ap.add_argument("--per-shard", type=int, default=16384)
ap.add_argument("--summary", default="")
a = ap.parse_args()

with open(a.rank) as f:
    d = json.load(f)
rank, counts = d["rank"], d["counts"]
with open(a.tokenizer) as f:
    added = sorted(t["id"] for t in json.load(f).get("added_tokens", []))
if a.vocab_size % a.shards:
    sys.exit("vocab size is not a multiple of the shard count")
size = a.vocab_size // a.shards
count_of = dict(zip(rank, counts))
total = sum(counts)
ids, rows = [], []
for s in range(a.shards):
    lo, hi = s * size, (s + 1) * size
    special = [t for t in added if lo <= t < hi]
    if len(special) > a.per_shard:
        sys.exit(f"shard {s}: {len(special)} added tokens exceed the block")
    block = list(special)
    have = set(block)
    for t in rank:  # most frequent first
        if len(block) == a.per_shard:
            break
        if lo <= t < hi and t not in have:
            block.append(t); have.add(t)
    frequent = len(block) - len(special)
    t = lo
    while len(block) < a.per_shard and t < hi:  # filler: lowest unlisted ids of the shard
        if t not in have:
            block.append(t); have.add(t)
        t += 1
    if len(block) != a.per_shard:
        sys.exit(f"shard {s} has fewer than {a.per_shard} ids")
    block.sort()
    in_shard = sum(c for t, c in count_of.items() if lo <= t < hi)
    covered = sum(count_of.get(t, 0) for t in block)
    rows.append({"shard": s, "ids": [lo, hi], "added_tokens": len(special), "by_frequency": frequent,
                 "filler": a.per_shard - frequent - len(special), "share_of_counted_tokens": round(in_shard / total, 6),
                 "covered_share_of_shard": round(covered / in_shard, 6) if in_shard else None})
    ids += block
assert len(ids) == len(set(ids)) == a.shards * a.per_shard and all(0 <= t < a.vocab_size for t in ids)
covered = sum(count_of.get(t, 0) for t in ids)
summary = {"what": "draft token map: one block of ids per vocabulary shard, ascending inside a block",
           "vocab_size": a.vocab_size, "shards": a.shards, "per_shard": a.per_shard, "ids": len(ids),
           "counted_tokens": total, "distinct_counted": len(rank), "covered_share": round(covered / total, 6),
           "blocks": rows}
torch.save(ids, a.out)
print(json.dumps(summary, indent=1))
if a.summary:
    with open(a.summary, "w") as f:
        json.dump(summary, f, indent=1)
