"""Pool and state-slot usage over a server log's status lines.

usage: usage_dist.py <label>=<server.log> ...
Reads 'full token usage' and 'mamba usage' from every prefill and decode status line that carries both and prints the median, the
90th percentile and the maximum of each, with the state-slot count from the server arguments.
"""
import re, sys


def q(v, x):
    v = sorted(v)
    return v[min(len(v) - 1, int(len(v) * x))] if v else float("nan")


print(f"{'arm':6s} {'lines':>6s} {'state slots':>11s} {'pool p50':>9s} {'p90':>5s} {'max':>5s} {'slots p50':>10s} {'p90':>5s} {'max':>5s} {'max used slots':>14s}")
for arg in sys.argv[1:]:
    label, path = arg.split("=", 1)
    data = open(path, "rb").read()
    m = re.search(rb"max_mamba_cache_size: (\d+)", data)
    full, mam = [], []
    for line in data.split(b"\n"):
        a = re.search(rb"full token usage: ([0-9.]+),.*?mamba usage: ([0-9.]+)", line)
        if a:
            full.append(float(a.group(1)))
            mam.append(float(a.group(2)))
    slots = next((int(g) for g in (m.groups() if m else ()) if g), 0)
    used = f"{max(mam) * slots:.0f}" if slots else "?"
    print(f"{label:6s} {len(mam):6d} {slots or '?':>11} {q(full, .5):9.2f} {q(full, .9):5.2f} {max(full):5.2f} {q(mam, .5):10.2f} {q(mam, .9):5.2f} {max(mam):5.2f} {used:>14s}")
