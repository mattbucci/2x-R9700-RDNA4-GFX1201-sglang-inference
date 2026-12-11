"""Summarise cache_hit_consistency.py receipts of several boots, one row per boot.

usage: cache_consistency_summary.py <out.json> <receipt.json>...
A is a repeat of the same request (full prefix hit); B is the follow-up turn on the first reply (the prefix ends in
decoded tokens). 'worse' counts hits that leave the fresh text earlier than a second fresh run does. The logprob
columns are the largest first-token top-5 delta in nats, hit against fresh and fresh against fresh.
"""
import json, os, sys

out, files = sys.argv[1], sys.argv[2:]


def mx(rows, key):
    v = [r["first_token_top5_max_abs_logprob_delta"].get(key) for r in rows]
    v = [x for x in v if x is not None]
    return max(v) if v else None


res = []
print(f"{'boot':14s} {'cells':>5s} {'worse':>5s} {'A same':>6s} {'B same':>6s} {'A fresh same':>12s} {'B fresh same':>12s} "
      f"{'A hit dlogp':>11s} {'A floor':>8s} {'B hit dlogp':>11s} {'B floor':>8s} {'hit s / fresh s':>15s}")
for f in files:
    d = json.load(open(f)); rows = d["results"]
    a_ff = sum(1 for r in rows if r["A_fresh_fresh_prefix"] >= r["A_len"][0] and r["A_len"][0] == r["A_len"][2])
    b_ff = sum(1 for r in rows if r["B_fresh_fresh_prefix"] >= r["B_len"][0] and r["B_len"][0] == r["B_len"][2])
    row = dict(boot=d.get("tag") or os.path.basename(f), cells=len(rows), worse_than_floor=d["mismatches"],
               a_same=sum(1 for r in rows if r["A_same"]), b_same=sum(1 for r in rows if r["B_same"]),
               a_fresh_same=a_ff, b_fresh_same=b_ff,
               a_hit_dlogp=mx(rows, "A_hit_vs_fresh"), a_floor_dlogp=mx(rows, "A_fresh_vs_fresh"),
               b_hit_dlogp=mx(rows, "B_hit_vs_fresh"), b_floor_dlogp=mx(rows, "B_fresh_vs_fresh"),
               a_hit_s=round(sum(r["secs"][1] for r in rows), 1), a_fresh_s=round(sum(r["secs"][0] for r in rows), 1),
               prompt_tokens=sorted({r["prompt_tokens"] for r in rows}))
    res.append(row)
    print(f"{row['boot']:14s} {row['cells']:5d} {row['worse_than_floor']:5d} {row['a_same']:6d} {row['b_same']:6d} "
          f"{row['a_fresh_same']:12d} {row['b_fresh_same']:12d} {str(row['a_hit_dlogp']):>11s} {str(row['a_floor_dlogp']):>8s} "
          f"{str(row['b_hit_dlogp']):>11s} {str(row['b_floor_dlogp']):>8s} {row['a_hit_s']:7.1f} / {row['a_fresh_s']:<7.1f}")
json.dump(dict(what="cache_hit_consistency.py per boot: hits against fresh prefills, judged against a second fresh run "
                    "of the same boot; dlogp is the largest first-token top-5 logprob delta in nats", boots=res),
          open(out, "w"), indent=1)
