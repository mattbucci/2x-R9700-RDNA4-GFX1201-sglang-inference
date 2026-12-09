#!/usr/bin/env python3
"""Gate a boot on the cache split it reports: pool_gate.py <server.log> <min running requests> <min pool tokens>

Prints the token pool, the running-request limit and the state slots the server settled on; exit 1 when the limit
or the pool is below the minimum (or the line is missing).
"""
import re, sys

data = open(sys.argv[1], "rb").read()
need_run, need_pool = int(sys.argv[2]), int(sys.argv[3])
m = re.search(rb"max_total_num_tokens=(\d+), chunked_prefill_size=\d+, max_prefill_tokens=\d+, max_running_requests=(\d+)", data)
s = re.search(rb"max_mamba_cache_size: (\d+)", data)
if not m:
    print("pool gate: no pool line in the server log: FAIL")
    sys.exit(1)
pool, run = int(m.group(1)), int(m.group(2))
ok = run >= need_run and pool >= need_pool
print(f"pool gate: pool {pool} tokens (need {need_pool}), {run} running requests (need {need_run}), "
      f"{s.group(1).decode() if s else '?'} state slots: {'OK' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
