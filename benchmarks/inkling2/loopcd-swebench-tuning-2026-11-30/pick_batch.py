"""Print the instance ids of batch N: a seeded, stratified sample (7 stock-resolved, 5 stock-unresolved per batch)."""
import json, random, sys
scores, batch = sys.argv[1], int(sys.argv[2])
S = [json.loads(l) for l in open(scores)]
res = sorted(s["instance_id"] for s in S if s["resolved"]); unr = sorted(s["instance_id"] for s in S if not s["resolved"])
r = random.Random(20261130); r.shuffle(res); r.shuffle(unr)
b = batch - 1
print(" ".join(res[7 * b: 7 * b + 7] + unr[5 * b: 5 * b + 5]))
