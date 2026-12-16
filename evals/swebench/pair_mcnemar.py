#!/usr/bin/env python3
"""Exact two-sided McNemar test for pairs of scored SWE-bench cells.

    pair_mcnemar.py <runs dir> <cell a>:<cell b> [<cell a>:<cell b> ...] [--json out.json]

Each cell is a run directory with a scores.jsonl; a pair is compared on the instances both cells scored.
"""
import argparse, json, sys
from math import comb
from pathlib import Path


def rows(path):
    return {r["instance_id"]: bool(r["resolved"])
            for r in (json.loads(l) for l in Path(path).read_text().splitlines() if l.strip())}


def mcnemar_exact(b, c):
    """Two-sided exact p for b and c discordant pairs."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def compare(ra, rb):
    common = sorted(set(ra) & set(rb))
    only_a, only_b = sum(ra[i] and not rb[i] for i in common), sum(rb[i] and not ra[i] for i in common)
    return {"paired": len(common), "a_resolved": sum(ra[i] for i in common), "b_resolved": sum(rb[i] for i in common),
            "both": sum(ra[i] and rb[i] for i in common), "a_only": only_a, "b_only": only_b,
            "mcnemar_exact_p": round(mcnemar_exact(only_a, only_b), 4)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs_dir")
    p.add_argument("pairs", nargs="+", metavar="A:B")
    p.add_argument("--json", help="write the comparisons to this file")
    a = p.parse_args(argv)
    runs, out = Path(a.runs_dir), []
    for pair in a.pairs:
        ca, _, cb = pair.partition(":")
        r = {"a": ca, "b": cb, **compare(rows(runs / ca / "scores.jsonl"), rows(runs / cb / "scores.jsonl"))}
        out.append(r)
        print(f"{ca} {r['a_resolved']} vs {cb} {r['b_resolved']} of {r['paired']} paired: "
              f"only {ca} {r['a_only']}, only {cb} {r['b_only']}, p = {r['mcnemar_exact_p']:.2f}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
