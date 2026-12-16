#!/usr/bin/env python3
"""Aggregate bake-off scores into a per-model × per-scaffold resolved-rate
table. Reads both the original
`evals/swebench/runs/<preset>-<scaffold>-v2/` layout and the external
`/data/bakeoff/runs/<preset>-<scaffold>/` layout and writes:

  - `benchmarks/quality/bakeoff-<preset>-<scaffold>.json` — one tracked
    JSON per (preset, scaffold) cell. Matches the existing 1-file-per-
    artifact convention used for MMLU / HumanEval snapshots.
  - `evals/swebench/bake-off-<date>.md` — combined Markdown view across
    all cells, plus per-instance scaffold-disagreement table ("same
    model, different verdict per scaffold" — diagnoses model-failure
    vs scaffold-failure).

The raw per-instance rollouts under evals/swebench/runs/ stay
gitignored; the cell JSONs in benchmarks/quality/ are the persisted
record.

Usage:
    python evals/swebench/aggregate_bakeoff.py
    python evals/swebench/aggregate_bakeoff.py --runs-dir evals/swebench/runs
    python evals/swebench/aggregate_bakeoff.py --no-json   # markdown only
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="evals/swebench/runs",
                   help="Where the per-(preset, scaffold) result dirs live.")
    p.add_argument("--out", default=None,
                   help="Output Markdown file. Default: evals/swebench/bake-off-<date>.md")
    p.add_argument("--quality-dir", default="benchmarks/quality",
                   help="Where per-cell JSONs land (default: benchmarks/quality).")
    p.add_argument("--no-json", action="store_true",
                   help="Skip per-cell JSON writes; markdown only.")
    p.add_argument("--harness", default=None,
                   help="One-line harness description stored as `harness` in every cell "
                        "JSON written by this run; generate_charts.py prints it under the "
                        "bake-off chart so cells from different harnesses are never read as one matrix.")
    return p.parse_args(argv)


def resolve_output_paths(args, repo_root: Path = REPO_ROOT) -> tuple[Path, Path]:
    """Resolve both outputs against the repository, never the runs directory."""
    quality_dir = Path(args.quality_dir).expanduser()
    if not quality_dir.is_absolute():
        quality_dir = repo_root / quality_dir

    if args.out:
        out_path = Path(args.out).expanduser()
        if not out_path.is_absolute():
            out_path = repo_root / out_path
    else:
        out_path = (
            repo_root
            / "evals"
            / "swebench"
            / f"bake-off-{time.strftime('%Y-%m-%d')}.md"
        )
    return quality_dir.resolve(), out_path.resolve()


def first_model_path(run_dir: Path) -> str | None:
    """Pull model_name_or_path off the first prediction line, if present."""
    pred = run_dir / "predictions.jsonl"
    if not pred.exists():
        return None
    try:
        with pred.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                return obj.get("model_name_or_path")
    except Exception:
        return None
    return None


def display_path(path: Path, repo_root: Path) -> str:
    try:
        return str(path.relative_to(repo_root))
    except ValueError:
        # Runs kept in another checkout of this repository (a worktree aggregating the main tree's runs):
        # the receipt names the repository path, never a host path.
        if path.parts[-4:-1] == ("evals", "swebench", "runs"):
            return str(Path(*path.parts[-4:]))
        return str(path)


# Harness line per run tag, written into every cell JSON so generate_charts.py labels
# a matrix by the harness it ran under instead of merging it with an older one.
# Exact tag first, then the longest prefix (so `v5-qwopus` inherits `v5`'s line).
TAG_HARNESS = {
    "v5": ("v5 harness: official per-instance SWE-bench Docker image, no network, opaque work tree, "
           "prompt on stdin, 32,000-token output cap, 29-min wall; Qwen3.8-27B-FP8 DSpark preset, CTX=262144"),
    "v5-qwopus": ("v5 harness: official per-instance SWE-bench Docker image, no network, opaque work tree, "
                  "prompt on stdin, 32,000-token output cap, 29-min wall, oh-my-pi 18.12.2; "
                  "Qwopus3.8-27B-Coder-Flash block-FP8 through the qwen38 preset (DSpark, CTX=262144); "
                  "git-peek audit 0 exposed"),
}


def harness_for_preset(preset: str) -> str | None:
    """Default harness line for a `<preset>-<tag>` row label (None when the tag is unknown)."""
    for tag in sorted(TAG_HARNESS, key=len, reverse=True):
        if preset.endswith("-" + tag):
            return TAG_HARNESS[tag]
    return None


def write_cell_json(preset: str, scaffold: str, run_dir: Path,
                    summary: dict, quality_dir: Path,
                    repo_root: Path, harness: str | None = None) -> Path:
    """Write benchmarks/quality/bakeoff-<preset>-<scaffold>.json for one cell."""
    quality_dir.mkdir(parents=True, exist_ok=True)
    out = quality_dir / f"bakeoff-{preset}-{scaffold}.json"

    total = summary.get("total_predictions", 0)
    resolved = summary.get("resolved", 0)
    rate = summary.get("resolve_rate_pct")
    if rate is None and total:
        rate = round(100.0 * resolved / total, 1)

    counts = {"resolved": resolved}
    for label in ("unresolved", "error", "empty_patch",
                  "incomplete", "submitted", "completed"):
        # Prefer direct count from the summary (schema v2); fall back to
        # per_instance iteration for older summaries that only have ids.
        n = summary.get(label)
        if not isinstance(n, int):
            n = 0
            for v in (summary.get("per_instance") or {}).values():
                if v == label or v == label.split("_")[0]:
                    n += 1
        counts[label] = n

    payload = {
        "preset": preset,
        "scaffold": scaffold,
        "model_path": first_model_path(run_dir),
        "total_predictions": total,
        "resolve_rate_pct": rate,
        **counts,
        "harness_returncode": summary.get("harness_returncode"),
        "run_dir": display_path(run_dir, repo_root),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    # A re-aggregation keeps a cell's own harness line (hand-written for presets that share a
    # run tag with another model) and, when nothing else changed, its timestamp.
    try:
        prior = json.loads(out.read_text())
    except (OSError, ValueError):
        prior = {}
    harness = harness or prior.get("harness") or harness_for_preset(preset)
    if harness:
        payload["harness"] = harness
    if summary.get("rescored"):
        payload["rescored"] = summary["rescored"]
    if preset.endswith("-v2"):
        # The v2 lanes ran before the sandbox: 45-61 % of their sessions read the upstream fix
        # (git history / web tools; FP8_BAKEOFF_SETUP.md "answer leak"). Kept as receipts, never charted.
        payload["superseded"] = ("answer-leak audit: 45-61 % of v2 sessions exposed; "
                                 "superseded by the sandboxed v3+ lanes")
    # Hand-written fields of the cell's receipt (wall_sessions, a superseded note) survive a re-aggregation.
    for key, value in prior.items():
        payload.setdefault(key, value)
    if prior and {k: v for k, v in prior.items() if k != "timestamp"} == \
            {k: v for k, v in payload.items() if k != "timestamp"}:
        payload["timestamp"] = prior.get("timestamp", payload["timestamp"])
    out.write_text(json.dumps(payload, indent=2) + "\n")
    return out


# claw-code retired 2026-08-30 (unmaintained): dropped from new tables; the run-dir
# regexes below still recognize historical claw cells on disk.
SCAFFOLDS = ("opencode", "opencode-dcp", "little-coder", "little-coder-rtk", "omp", "prime", "dcode")
_SCAFFOLD_ALT = "opencode-dcp|opencode|little-coder-rtk|little-coder|claw-code|omp|prime|dcode"
LEGACY_RUN_RE = re.compile(rf"^(.*)-({_SCAFFOLD_ALT})-v2$")
EXTERNAL_RUN_RE = re.compile(rf"^(.*)-({_SCAFFOLD_ALT})$")
# run_model_cycle.sh RUN_TAG layout: <preset>-<scaffold>-<tag> scored in place by
# score_cells.sh (scores.jsonl + docker-score report). The tag is kept in the row
# label (`qwen38-v3`) so a re-run under a changed harness never overwrites or
# blends with the earlier tag's cell.
TAGGED_RUN_RE = re.compile(rf"^(.*)-({_SCAFFOLD_ALT})-(v\d[\w.-]*)$")


def _read_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _scores_counts(path: Path) -> tuple[int, int]:
    """Return (total, resolved) from the persisted per-instance scores."""
    total = 0
    resolved = 0
    with path.open() as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
            total += 1
            resolved += row.get("resolved") is True
    return total, resolved


def _external_summary(run_dir: Path) -> dict | None:
    """Map a schema-v2 Docker report into the local aggregate schema.

    `scores.jsonl` is the independent total/resolved gate. The Docker report is
    mandatory because scores alone cannot distinguish unresolved instances
    from empty patches and harness errors.
    """
    scores_path = run_dir / "scores.jsonl"
    score_total, score_resolved = _scores_counts(scores_path)

    # swebench names the report <model_name_or_path with / -> __>.<run_id>.json;
    # score_cells.sh uses the run-dir name as run_id, the July matrix used
    # sglang/sweep as the model, the cycles use sglang/<preset>.
    reports = sorted((run_dir / "docker-score").glob(f"*.{run_dir.name}.json"))
    report = _read_summary(reports[-1]) if reports else None
    if report is None or report.get("schema_version") != 2:
        return None

    field_map = {
        "resolved_instances": "resolved",
        "unresolved_instances": "unresolved",
        "empty_patch_instances": "empty_patch",
        "error_instances": "error",
        "submitted_instances": "submitted",
        "completed_instances": "completed",
        "total_instances": "total_predictions",
    }
    if any(not isinstance(report.get(source), int) for source in field_map):
        return None
    summary = {
        destination: report[source]
        for source, destination in field_map.items()
    }
    incomplete_ids = report.get("incomplete_ids")
    if not isinstance(incomplete_ids, list):
        return None
    summary["incomplete"] = len(incomplete_ids)
    total = summary["total_predictions"]
    summary["resolve_rate_pct"] = (
        round(100.0 * summary["resolved"] / total, 1) if total else None
    )

    if summary["resolved"] != score_resolved:
        raise ValueError(
            f"resolved mismatch for {run_dir}: Docker report "
            f"{summary['resolved']} != scores.jsonl {score_resolved}"
        )
    if summary["total_predictions"] != score_total:
        raise ValueError(
            f"total mismatch for {run_dir}: Docker report "
            f"{summary['total_predictions']} != scores.jsonl {score_total}"
        )

    per_instance = {}
    for ids_key, label in (
        ("resolved_ids", "resolved"),
        ("unresolved_ids", "unresolved"),
        ("empty_patch_ids", "empty_patch"),
        ("error_ids", "error"),
        ("incomplete_ids", "incomplete"),
    ):
        for instance_id in report.get(ids_key) or []:
            per_instance[str(instance_id)] = label
    if per_instance:
        summary["per_instance"] = per_instance
    # rescore_merge.py folded a partial rescoring into this cell: the receipt says which pass and how many rows.
    rescored = report.get("rescored")
    if isinstance(rescored, dict) and isinstance(rescored.get("instance_ids"), list):
        summary["rescored"] = {"tag": str(rescored.get("tag")), "instances": len(rescored["instance_ids"])}
    return summary


def discover_runs(runs_dir: Path):
    """Yield (preset, scaffold, summary_dict) tuples for each completed run."""
    if not runs_dir.exists():
        return

    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir():
            continue
        if "." in d.name or "-superseded-" in d.name:
            # .empty-pre-devrole-*, .partial-*, .superseded-*, <lane>-superseded-<date>: parked, never published
            continue
        legacy_match = LEGACY_RUN_RE.match(d.name)
        if legacy_match and (d / "scores-docker-summary.json").exists():
            # sister-rig cycle layout (summary JSON written by its scorer)
            preset, scaffold = legacy_match.group(1), legacy_match.group(2)
            yield preset, scaffold, d, _read_summary(
                d / "scores-docker-summary.json"
            )
            continue

        tagged_match = TAGGED_RUN_RE.match(d.name)
        if tagged_match:
            preset, scaffold, tag = tagged_match.groups()
            if not (d / "scores.jsonl").exists():
                # rolled out but not scored yet: show as queued
                yield f"{preset}-{tag}", scaffold, d, None
                continue
            summary = _external_summary(d)
            if summary is not None:
                yield f"{preset}-{tag}", scaffold, d, summary
            continue

        external_match = EXTERNAL_RUN_RE.match(d.name)
        if not external_match or not (d / "scores.jsonl").exists():
            continue
        preset, scaffold = external_match.group(1), external_match.group(2)
        summary = _external_summary(d)
        if summary is not None:
            yield preset, scaffold, d, summary


def main(argv=None):
    args = parse_args(argv)
    runs_dir = Path(args.runs_dir).resolve()
    repo_root = REPO_ROOT
    quality_dir, out_path = resolve_output_paths(args, repo_root)

    # Group: results[preset][scaffold] = summary
    results = defaultdict(dict)
    paths = defaultdict(dict)
    cell_jsons = []
    external_layout = False
    for preset, scaffold, run_dir, summary in discover_runs(runs_dir):
        external_layout = external_layout or bool(EXTERNAL_RUN_RE.match(run_dir.name))
        results[preset][scaffold] = summary
        paths[preset][scaffold] = run_dir
        if summary and not args.no_json:
            cell_jsons.append(
                write_cell_json(preset, scaffold, run_dir, summary,
                                quality_dir, repo_root, harness=args.harness)
            )

    # Special-case: the legacy `coder-30b-docker-v2` dir is the opencode
    # cell for coder-30b-eval but doesn't follow the
    # `<preset>-<scaffold>-v2` naming. Pick it up whenever the opencode
    # slot for coder-30b-eval is empty.
    legacy = runs_dir / "coder-30b-docker-v2"
    if legacy.exists() and "opencode" not in results.get("coder-30b-eval", {}):
        summary_path = legacy / "scores-docker-summary.json"
        summary = None
        if summary_path.exists():
            try:
                summary = json.loads(summary_path.read_text())
            except Exception:
                pass
        results.setdefault("coder-30b-eval", {})["opencode"] = summary
        paths.setdefault("coder-30b-eval", {})["opencode"] = legacy
        if summary and not args.no_json:
            cell_jsons.append(
                write_cell_json("coder-30b-eval", "opencode", legacy, summary,
                                quality_dir, repo_root, harness=args.harness)
            )

    rows = []
    for preset in sorted(results.keys()):
        cells = [preset]
        for scaffold in SCAFFOLDS:
            s = results[preset].get(scaffold)
            if s is None:
                if scaffold in results[preset]:
                    cells.append("queued")
                else:
                    cells.append("—")
                continue
            r = s.get("resolved", 0)
            t = s.get("total_predictions", 0)
            rate = s.get("resolve_rate_pct")
            if rate is None and t:
                rate = round(100.0 * r / t, 1)
            cells.append(f"{r}/{t} = {rate}%" if t else "0/0")
        rows.append(cells)

    lines = []
    lines.append(f"# SWE-bench Lite bake-off — {time.strftime('%Y-%m-%d')}")
    lines.append("")
    lines.append("Per-model × per-scaffold resolved-rate. Each cell is "
                 "`<resolved>/<total> = <rate>%` from the official SWE-bench "
                 "Docker harness (a Docker report plus `scores.jsonl` per "
                 "published run).")
    lines.append("")
    if external_layout:
        lines.append("## Comparability")
        lines.append("")
        lines.append(
            "The scoring instrument is the official SWE-bench Docker harness, "
            "matching the sister-rig score class. The `/data/bakeoff/runs` "
            "rollouts were produced host-side with `--no-venv`, CTX=131072, "
            "TIMEOUT=1800, SHARDS=1-2, and watchdog-restarted serving. Rankings "
            "are comparable within this matrix; absolute resolve rates are not "
            "head-to-head comparable with rollouts that used an in-container "
            "test loop."
        )
        lines.append("")
        lines.append(
            "Paused or unscored directories without `scores.jsonl`, and "
            "`.empty-pre-devrole-*` runs, are intentionally excluded. Their "
            "predictions remain under `/data/bakeoff/runs` for later resumption."
        )
        lines.append("")
    lines.append("| Model preset | " + " | ".join(SCAFFOLDS) + " |")
    lines.append("|" + "---|" * 1 + ":---:|" * len(SCAFFOLDS))
    for cells in rows:
        lines.append("| `" + cells[0] + "` | " + " | ".join(cells[1:]) + " |")
    lines.append("")

    # Scaffold disagreement: same model, different verdict per scaffold.
    lines.append("## Scaffold disagreement (same model, different verdict)")
    lines.append("")
    disagreements = []
    for preset, by_sc in results.items():
        per_inst = defaultdict(dict)
        for sc, s in by_sc.items():
            if not s:
                continue
            for iid, label in (s.get("per_instance") or {}).items():
                per_inst[iid][sc] = label
        for iid, by_sc_label in per_inst.items():
            labels = set(by_sc_label.values())
            if len(labels) > 1:
                disagreements.append((preset, iid, by_sc_label))
    if disagreements:
        lines.append(f"{len(disagreements)} disagreements found.")
        lines.append("")
        lines.append("| Model | Instance | " + " | ".join(SCAFFOLDS) + " |")
        lines.append("|" + "---|" * 2 + ":---:|" * len(SCAFFOLDS))
        for preset, iid, by_sc_label in disagreements[:50]:
            cells = [preset, iid]
            for sc in SCAFFOLDS:
                cells.append(by_sc_label.get(sc, "—"))
            lines.append("| `" + cells[0] + "` | `" + cells[1] + "` | "
                         + " | ".join(cells[2:]) + " |")
        if len(disagreements) > 50:
            lines.append(f"\n_({len(disagreements)-50} more truncated; see raw "
                         f"per-instance jsonls.)_")
    else:
        lines.append("None yet — most likely no scoring has run for any pair "
                     "of scaffolds on the same model.")
    lines.append("")
    lines.append("## Per-run paths")
    lines.append("")
    for preset, by_sc in sorted(paths.items()):
        for sc in SCAFFOLDS:
            p = by_sc.get(sc)
            if p:
                lines.append(f"- `{preset}-{sc}`: `{display_path(p, repo_root)}`")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path}", flush=True)
    for cells in rows:
        print("  " + " | ".join(cells))
    if cell_jsons:
        print(f"\nWrote {len(cell_jsons)} per-cell JSON(s) to "
              f"{display_path(quality_dir, repo_root)}/",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
