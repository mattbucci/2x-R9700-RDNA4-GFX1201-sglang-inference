"""Split the cold prefill events of a server log into first prompts and re-reads.

usage: cold_split.py <label>=<server.log>[,<server.log>...] ...
A cold event is a run of single-sequence prefill batches with zero cached tokens. Events under 12,000 tokens are
session starts (system prompt, tools and the issue); larger ones are whole-prompt re-reads of a running session.
Also prints how many small-new-token batches reused a cached prefix of 4,000 to 12,000 tokens (a session start that
found the shared system prompt in the cache).
"""
import re, sys

pat = re.compile(rb"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), full token usage: ([0-9.]+), "
                 rb"mamba usage: ([0-9.]+)")


def q(v, k):
    v = sorted(v)
    return v[min(len(v) - 1, len(v) * k // 10)] if v else float("nan")


print(f"{'lane':8s} {'batches':>8s} {'new tok':>10s} {'cached tok':>11s} {'starts cold':>11s} {'starts on prefix':>16s} "
      f"{'re-reads':>8s} {'re-read tok':>11s} {'median':>7s} {'p90':>7s} {'pool at re-read p50/p90':>23s} {'state slots p50/p90':>19s}")
for spec in sys.argv[1:]:
    label, _, paths = spec.partition("=")
    starts = prefix = 0; events = []; tot_new = tot_c = n_b = 0
    for path in paths.split(","):
        cur = None
        for s, n, c, u, mu in pat.findall(open(path, "rb").read()):
            s, n, c, u, mu = int(s), int(n), int(c), float(u), float(mu)
            n_b += 1; tot_new += n; tot_c += c
            if s == 1 and 4000 <= c <= 12000 and n < 4000:
                prefix += 1
            cold = s == 1 and c == 0 and n >= 2048
            if cold and n == 8192:
                if cur is None:
                    cur = dict(tok=0, u=u, mu=mu)
                cur["tok"] += n
            else:
                if cur is not None:
                    if s == 1 and c == 0:
                        cur["tok"] += n
                    events.append(cur); cur = None
                elif cold:
                    events.append(dict(tok=n, u=u, mu=mu))
        if cur is not None:
            events.append(cur)
    small = [e for e in events if e["tok"] < 12000]; big = [e for e in events if e["tok"] >= 12000]
    print(f"{label:8s} {n_b:8d} {tot_new:10d} {tot_c:11d} {len(small):11d} {prefix:16d} {len(big):8d} "
          f"{sum(e['tok'] for e in big):11d} {q([e['tok'] for e in big], 5):7.0f} {q([e['tok'] for e in big], 9):7.0f} "
          f"{q([e['u'] for e in big], 5):11.2f} /{q([e['u'] for e in big], 9):5.2f}      {q([e['mu'] for e in big], 5):8.2f} /{q([e['mu'] for e in big], 9):5.2f}")
