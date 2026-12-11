#!/usr/bin/env python3
"""Scaffold disagreement for one model: which instances the scaffolds resolve together, and which only some do.

    python evals/swebench/scaffold_disagreement.py --runs-dir evals/swebench/runs --preset qwen38 --tag v5 \
        --out benchmarks/quality/scaffold-disagreement-qwen38-v5.json

Reads the scored run directories `<preset>-<scaffold>-<tag>` (the layout `aggregate_bakeoff.py` publishes cells
from) and writes the per-instance verdict of every scaffold with these summaries: instances by number of
scaffolds that resolved them, the union and the intersection, instances only one scaffold resolved or only one
missed, and for every pair of scaffolds the discordant counts with an exact two-sided McNemar p-value.
`aggregate_bakeoff.py` prints the first 50 disagreeing instances into its combined view; this is the full table.
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate_bakeoff as ab  # noqa: E402


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="evals/swebench/runs")
    p.add_argument("--preset", required=True, help="preset part of the run directory names, e.g. qwen38")
    p.add_argument("--tag", required=True, help="harness tag of the run directory names, e.g. v5")
    p.add_argument("--exclude", default="", help="comma list of scaffolds to leave out")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    skip = {s for s in a.exclude.split(",") if s}

    cells = {}
    for preset, scaffold, run_dir, summary in ab.discover_runs(Path(a.runs_dir).resolve()):
        if preset == f"{a.preset}-{a.tag}" and summary and summary.get("per_instance"):
            cells[scaffold] = summary
    scaffolds = [s for s in ab.SCAFFOLDS if s in cells and s not in skip]
    if len(scaffolds) < 2:
        print(f"fewer than two scored scaffolds for {a.preset}-{a.tag}: {scaffolds}")
        return 2
    ids = sorted(set().union(*(cells[s]["per_instance"] for s in scaffolds)))
    verdict = {i: {s: cells[s]["per_instance"].get(i, "missing") for s in scaffolds} for i in ids}
    solved = {i: [s for s in scaffolds if verdict[i][s] == "resolved"] for i in ids}
    n = len(scaffolds)

    by_count = {str(k): sum(1 for i in ids if len(solved[i]) == k) for k in range(n + 1)}
    only = {s: sorted(i for i in ids if solved[i] == [s]) for s in scaffolds}
    missed_only = {s: sorted(i for i in ids if len(solved[i]) == n - 1 and s not in solved[i]) for s in scaffolds}
    pairs = []
    for x in range(n):
        for y in range(x + 1, n):
            sx, sy = scaffolds[x], scaffolds[y]
            both = sum(1 for i in ids if sx in solved[i] and sy in solved[i])
            b = sum(1 for i in ids if sx in solved[i] and sy not in solved[i])
            c = sum(1 for i in ids if sy in solved[i] and sx not in solved[i])
            pairs.append({"a": sx, "b": sy, "both": both, "only_a": b, "only_b": c,
                          "neither": len(ids) - both - b - c, "mcnemar_p": float(f"{mcnemar_exact(b, c):.3g}")})
    doc = {
        "preset": a.preset, "tag": a.tag, "instances": len(ids), "scaffolds": scaffolds, "excluded": sorted(skip),
        "resolved": {s: sum(1 for i in ids if s in solved[i]) for s in scaffolds},
        "labels": {s: {lab: sum(1 for i in ids if verdict[i][s] == lab)
                       for lab in sorted({verdict[i][s] for i in ids})} for s in scaffolds},
        "instances_by_scaffolds_resolving": by_count,
        "resolved_by_all": by_count[str(n)], "resolved_by_any": len(ids) - by_count["0"],
        "resolved_by_majority": sum(1 for i in ids if 2 * len(solved[i]) > n),
        "disagreeing_instances": sum(1 for i in ids if 0 < len(solved[i]) < n),
        "resolved_only_by": {s: only[s] for s in scaffolds},
        "missed_only_by": {s: missed_only[s] for s in scaffolds},
        "pairs": pairs,
        "per_instance": verdict,
    }
    print(f"{a.preset}-{a.tag}: {len(ids)} instances, {n} scaffolds")
    print("resolved: " + ", ".join(f"{s} {doc['resolved'][s]}" for s in scaffolds))
    print("instances by number of scaffolds resolving: " + ", ".join(f"{k}: {v}" for k, v in by_count.items()))
    print(f"all {doc['resolved_by_all']}, any {doc['resolved_by_any']}, majority {doc['resolved_by_majority']}, "
          f"disagreeing {doc['disagreeing_instances']}")
    print("resolved only by: " + ", ".join(f"{s} {len(only[s])}" for s in scaffolds))
    print("missed only by: " + ", ".join(f"{s} {len(missed_only[s])}" for s in scaffolds))
    for q in pairs:
        print(f"  {q['a']} vs {q['b']}: both {q['both']}, only {q['a']} {q['only_a']}, only {q['b']} {q['only_b']}, "
              f"p {q['mcnemar_p']}")
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
