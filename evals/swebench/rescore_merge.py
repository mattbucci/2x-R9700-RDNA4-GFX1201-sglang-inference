#!/usr/bin/env python3
"""Fold a partial rescoring into a cell's score files (issue 74).

When the scorer's environment for some instances is repaired, a cell does not need all of its instances scored
again. Score the cell's own predictions for the repaired instances into a separate directory

  score_docker.py --predictions <dir>/predictions.jsonl --out <dir>/scores.jsonl --run-id <cell>-<tag> --fresh

and fold the result in:

  rescore_merge.py <run_dir> <dir> --tag issue74 [--dry-run]

The cell's scores.jsonl and Docker report are replaced. The originals stay beside them as scores.pre-<tag>.jsonl
and docker-score/<report>.pre-<tag>.json, every rescored row carries "rescored": "<tag>", and the report lists the
rescored instances. The tool refuses when a rescored patch differs from the cell's own prediction, when an instance
is not part of the cell, and (without --allow-lost) when an instance that was resolved comes back unresolved.
"""
import argparse, json, os, sys
from pathlib import Path

VERDICT_KEYS = ("resolved_ids", "unresolved_ids", "empty_patch_ids", "error_ids")


def read_rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def find_report(score_dir: Path, run_id: str) -> Path:
    reports = sorted(p for p in score_dir.glob(f"*.{run_id}.json") if not p.name.startswith("binary-dropped."))
    if not reports:
        raise SystemExit(f"no Docker report *.{run_id}.json under {score_dir}")
    return reports[-1]


def verdict(report, iid):
    for key in VERDICT_KEYS:
        if iid in report.get(key, []):
            return key
    return None


def merge(rows, report, new_rows, new_report, tag):
    """Returns (rows, report, changes) with the rescored instances folded in. Inputs are not modified."""
    rows = [dict(r) for r in rows]
    report = json.loads(json.dumps(report))
    by_id = {r["instance_id"]: r for r in rows}
    new_by_id = {r["instance_id"]: r for r in new_rows}
    changes = []
    for iid in new_report.get("submitted_ids", []):
        if iid not in by_id or iid not in report.get("submitted_ids", []):
            raise SystemExit(f"{iid} was rescored but is not an instance of this cell")
        after = verdict(new_report, iid)
        if after is None:
            raise SystemExit(f"{iid}: the rescoring report gives no verdict (incomplete run?)")
        before = verdict(report, iid)
        for key in VERDICT_KEYS + ("completed_ids", "incomplete_ids"):
            if iid in report.get(key, []):
                report[key].remove(iid)
        report.setdefault(after, []).append(iid)
        if after in ("resolved_ids", "unresolved_ids"):
            report.setdefault("completed_ids", []).append(iid)
        row, new = by_id[iid], new_by_id[iid]
        row["resolved"], row["patch_applied"], row["rescored"] = bool(new["resolved"]), bool(new["patch_applied"]), tag
        for key in ("httpbin", "cpus"):   # how the scorer ran this instance (local_httpbin.py, CPU_LIMITS)
            if key in new:
                row[key] = new[key]
        changes.append({"instance_id": iid, "before": (before or "none")[:-4], "after": after[:-4]})
    for key in VERDICT_KEYS + ("completed_ids",):
        report[key] = sorted(report.get(key, []))
    report["resolved_instances"] = len(report["resolved_ids"])
    report["unresolved_instances"] = len(report["unresolved_ids"])
    report["empty_patch_instances"] = len(report["empty_patch_ids"])
    report["error_instances"] = len(report["error_ids"])
    report["completed_instances"] = len(report["completed_ids"])
    done = {c["instance_id"] for c in changes}
    prior = [i for i in report.get("rescored", {}).get("instance_ids", []) if i not in done]
    report["rescored"] = {"tag": tag, "instance_ids": sorted(prior + list(done))}
    if sum(bool(r["resolved"]) for r in rows) != report["resolved_instances"]:
        raise SystemExit("merged rows and merged report disagree on the resolved count")
    return rows, report, changes


def same_patches(cell_preds, new_preds):
    """Instance ids whose rescored patch is not the cell's own prediction."""
    own = {r["instance_id"]: r.get("model_patch") or "" for r in read_rows(cell_preds)}
    return sorted(r["instance_id"] for r in read_rows(new_preds) if own.get(r["instance_id"]) != (r.get("model_patch") or ""))


def write_atomic(path: Path, text: str):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir")
    p.add_argument("rescored_dir")
    p.add_argument("--tag", required=True)
    p.add_argument("--run-id", help="run id of the rescoring (default <cell>-r74 style: the only report in rescored_dir)")
    p.add_argument("--allow-lost", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    run, new = Path(a.run_dir), Path(a.rescored_dir)
    cell_report_path = find_report(run / "docker-score", run.name)
    new_reports = sorted(p for p in (new / "docker-score").glob(f"*.{a.run_id}.json" if a.run_id else "*.json")
                         if not p.name.startswith(("binary-dropped.", "predictions.")))
    if len(new_reports) != 1:
        raise SystemExit(f"expected one rescoring report under {new / 'docker-score'}, found {len(new_reports)}")
    differ = same_patches(run / "predictions.jsonl", new / "predictions.jsonl")
    if differ:
        raise SystemExit(f"rescored patches differ from the cell's predictions: {', '.join(differ[:5])}")
    rows, report, changes = merge(read_rows(run / "scores.jsonl"), json.loads(cell_report_path.read_text()),
                                  read_rows(new / "scores.jsonl"), json.loads(new_reports[0].read_text()), a.tag)
    lost = [c["instance_id"] for c in changes if c["before"] == "resolved" and c["after"] != "resolved"]
    gained = [c["instance_id"] for c in changes if c["before"] != "resolved" and c["after"] == "resolved"]
    before = report["resolved_instances"] - len(gained) + len(lost)
    print(f"{run.name}: resolved {before} -> {report['resolved_instances']} of {report['total_instances']} "
          f"({len(changes)} rescored, {len(gained)} gained, {len(lost)} lost)")
    if lost and not a.allow_lost:
        raise SystemExit(f"resolved before, not after: {', '.join(lost)} (pass --allow-lost to accept)")
    if a.dry_run:
        return 0
    backups = [(run / "scores.jsonl", run / f"scores.pre-{a.tag}.jsonl"),
               (cell_report_path, cell_report_path.with_name(cell_report_path.name[:-5] + f".pre-{a.tag}.json"))]
    for src, dst in backups:
        if not dst.exists():
            dst.write_bytes(src.read_bytes())
    write_atomic(run / "scores.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    write_atomic(cell_report_path, json.dumps(report, indent=4) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
