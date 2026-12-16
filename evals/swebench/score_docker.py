#!/usr/bin/env python3
"""Docker SWE-bench scorer: wraps the official `swebench.harness.run_evaluation` (which runs
each prediction's patch + tests inside the upstream eval image) and emits scores.jsonl in the
SAME shape as score_local.py — {instance_id, resolved, patch_applied} — so the bake-off
orchestrator + aggregation are unchanged.

Authoritative + directly comparable to the 3090's docker numbers (host-side score_local runs
a few pp lower because it builds test envs from source). Agents still run host-side; only
scoring is dockerized.

The psf/requests instances are scored against a local httpbin behind the name httpbin.org (local_httpbin.py,
eval_container_shim.py): against the public service the dataset's own patch fails five of the six. Their score rows
carry "httpbin": "local"; if the local server cannot start they are scored against the public one and say so.

CPU_LIMITS names the instances whose tests depend on the host's speed; their eval container gets a CPU quota and their
score rows carry "cpus". `--cpu-limit INSTANCE=CPUS` adds or changes one for a run (0 removes it).

Usage:
    score_docker.py --predictions <preds.jsonl> --out <scores.jsonl> --run-id <cell> [--max-workers N]
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from patch_clean import clean_predictions  # noqa: E402
import local_httpbin  # noqa: E402

# Instance id -> CPUs for its eval container. An entry belongs here only when the dataset's own patch fails
# without the limit and resolves with it (gold_check.py); FP8_BAKEOFF_SETUP.md, "Gold check", has the receipts.
CPU_LIMITS = {
    # test_warn_big_data_best_loc wants a warning that is raised when a legend placement takes over a second;
    # idle, this host does it in about one. Gold: 0 of 3 without a limit, 3 of 3 at 0.5, 2 of 2 at 0.25.
    "matplotlib__matplotlib-23913": 0.5,
}


def cpu_limits(args, pred_ids):
    """The limits that apply to this prediction set: CPU_LIMITS, then --cpu-limit INSTANCE=CPUS (0 removes)."""
    limits = dict(CPU_LIMITS)
    for item in args:
        iid, _, cpus = item.partition("=")
        limits[iid] = float(cpus)
    return {i: c for i, c in limits.items() if c > 0 and i in set(pred_ids)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--run-id", required=True, help="unique tag per cell (e.g. coder-30b-a3b-opencode)")
    p.add_argument("--max-workers", type=int, default=8, help="concurrent eval containers")
    p.add_argument("--dataset", default="princeton-nlp/SWE-bench_Lite")
    p.add_argument("--split", default="test")
    p.add_argument("--tmpdir", default="/data/dockerscore-tmp")
    p.add_argument("--no-local-httpbin", action="store_true",
                   help="score the psf/requests instances against the public httpbin.org (the stock harness)")
    p.add_argument("--cpu-limit", action="append", default=[], metavar="INSTANCE=CPUS",
                   help="CPU quota for one instance's eval container, on top of CPU_LIMITS (0 removes a limit)")
    p.add_argument("--fresh", action="store_true",
                   help="clear prior run_evaluation logs/report for this run_id before scoring "
                        "(force a true re-evaluation instead of reusing skipped instances)")
    return p.parse_args()


def main():
    a = parse_args()
    preds = Path(a.predictions)
    if not preds.exists() or preds.stat().st_size == 0:
        print("no predictions; nothing to score"); sys.exit(0)

    pred_ids = []
    for line in open(preds):
        line = line.strip()
        if line:
            pred_ids.append(json.loads(line)["instance_id"])
    if not pred_ids:
        print("no instance ids in predictions"); sys.exit(0)

    os.makedirs(a.tmpdir, exist_ok=True)
    env = {**os.environ, "TMPDIR": a.tmpdir}
    # run from a per-cell scoring dir — the harness writes <model>.<run_id>.json to CWD
    scoredir = Path(a.out).parent / "docker-score"
    scoredir.mkdir(parents=True, exist_ok=True)
    # A binary-file stub makes the harness reverse the row's source hunks and still report the patch as
    # applied (patch_clean.py). Lanes captured before docker_sandbox.sh excluded binary files carry stubs
    # in predictions.jsonl, so the scorer drops them from the copy it scores; the lane's file is untouched.
    scored = scoredir / f"predictions.{a.run_id}.scored.jsonl"
    dropped = clean_predictions(str(preds), str(scored))
    for iid, paths in dropped.items():
        print(f"binary stub dropped [{a.run_id}] {iid}: {len(paths)} file(s), e.g. {paths[0]}")
    if dropped:
        preds = scored
    else:
        scored.unlink()
    # FRESH: run_evaluation SKIPS instances that already have logs under logs/run_evaluation/<run_id>,
    # so re-scoring a previously-run cell silently reuses the old (possibly broken) results. Clear the
    # prior per-instance logs + report so a re-score truly re-evaluates. (New cells have nothing here.)
    if a.fresh:
        import shutil as _sh
        _sh.rmtree(scoredir / "logs" / "run_evaluation" / a.run_id, ignore_errors=True)
        for old in scoredir.glob(f"*.{a.run_id}.json"):
            old.unlink()
    if dropped:   # after the --fresh cleanup, which removes every *.<run_id>.json
        (scoredir / f"binary-dropped.{a.run_id}.json").write_text(json.dumps(dropped, indent=1) + "\n")
    # --cache_level instance: the Lite eval images aren't all on dockerhub (404 → local build),
    # so KEEP them after building. First cell builds the ~300 instance images (~600GB), every
    # later cell reuses them — without this the harness rebuilds+discards per cell and the
    # rebuilds are flaky (whole cells came back all-errored). Pruned at matrix end. The images
    # live in the containerd image store (root in /etc/containerd/config.toml → /data/containerd),
    # not under dockerd's data-root; score_cells.sh checks that disk before starting.
    # psf/requests instances: a local httpbin behind the name httpbin.org, through the container shim.
    harness, httpbin, httpbin_mode = ["-m", "swebench.harness.run_evaluation"], None, None
    if local_httpbin.needed(pred_ids):
        httpbin_mode = "public"
        if not a.no_local_httpbin:
            try:
                httpbin = local_httpbin.start(a.run_id, Path(a.tmpdir) / "httpbin-certs")
                env.update(httpbin["env"])
                harness = [str(Path(__file__).resolve().parent / "eval_container_shim.py")]
                httpbin_mode = "local"
                print(f"local httpbin [{a.run_id}]: {httpbin['name']} at {httpbin['ip']}")
            except Exception as e:  # scoring goes on against the public service, and the rows say so
                print(f"LOCAL HTTPBIN UNAVAILABLE [{a.run_id}]: {e}; psf/requests instances are scored against httpbin.org")
    limits = cpu_limits(a.cpu_limit, pred_ids)
    if limits:
        env["SWE_EVAL_CPUS"] = json.dumps(limits)
        harness = [str(Path(__file__).resolve().parent / "eval_container_shim.py")]
        print(f"cpu limits [{a.run_id}]: {json.dumps(limits, sort_keys=True)}")
    cmd = [sys.executable, *harness,
           "--dataset_name", a.dataset, "--split", a.split,
           "--predictions_path", str(preds.resolve()),
           "--run_id", a.run_id, "--max_workers", str(a.max_workers),
           "--namespace", "none",         # BUILD images locally — the default namespace=swebench
                                          # PULLS from dockerhub (404 for unpublished Lite instances
                                          # like astropy, + anonymous pull rate-limit after ~150 → a
                                          # whole cell came back all-errored). Local build is reliable.
           "--cache_level", "instance",   # keep built images (~600GB on /data) → build once, reuse 30×
           "--instance_ids", *pred_ids]
    try:
        subprocess.run(cmd, cwd=str(scoredir), env=env, check=False)
    finally:
        if httpbin:
            local_httpbin.stop(httpbin["name"])

    reports = sorted(scoredir.glob(f"*.{a.run_id}.json"))
    if not reports:
        print(f"NO REPORT for run_id {a.run_id} — leaving scores unwritten (cell will retry)")
        sys.exit(1)
    rep = json.load(open(reports[-1]))
    resolved = set(rep.get("resolved_ids", []))
    completed = set(rep.get("completed_ids", []))   # patch applied + tests ran (resolved ∪ unresolved)
    empty = set(rep.get("empty_patch_ids", []))
    with open(a.out, "w") as f:
        for iid in pred_ids:
            row = {
                "instance_id": iid,
                "resolved": iid in resolved,
                "patch_applied": iid in completed,
                "scorer": "docker",
            }
            if httpbin_mode and iid.startswith(local_httpbin.PREFIX):
                row["httpbin"] = httpbin_mode
            if iid in limits:
                row["cpus"] = limits[iid]
            f.write(json.dumps(row) + "\n")
    print(f"docker score [{a.run_id}]: resolved={len(resolved)} applied={len(completed)} "
          f"empty={len(empty)} of {len(pred_ids)}")


if __name__ == "__main__":
    main()
