"""Mutation score of each fan-out run's own tests: plant one small bug at a time in the Go lines the run added,
then build and test inside the sandbox. killed = tests fail; survived = tests pass; non-viable = no build.

Usage: mutation_score.py <pinned checkout export> <out.json> <mutants per run> /data/fanout-runs/<tag> ..."""
import importlib.util, json, re, shutil, subprocess, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("rf", Path(__file__).resolve().parent / "run_fanout.py")
rf = importlib.util.module_from_spec(spec); spec.loader.exec_module(rf)
base, out, cap = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]); runs = sys.argv[4:]
MUT = Path("/data/fanout-runs/mutation"); MUT.mkdir(exist_ok=True); home = MUT / "home"; home.mkdir(exist_ok=True)
OPS = [(r"\+=", "-="), (r"(?<=\w) \+ (?=\w)", " - "), (r">=", "<"), (r"<=", ">"), (r"(?<![<>=!:])==", "!="),
       (r"!=", "=="), (r"&&", "||"), (r"\|\|", "&&"), (r"\breturn true\b", "return false"),
       (r"\breturn false\b", "return true"), (r"\+\+", "--"), (r"(?<![-<])> (?!=)", ">= "), (r"(?<![<-])< (?!=)", "<= ")]
def sandbox_go(tree, args, timeout=180):
    cmd = ["nice", "-n", "19"] + rf.bwrap_base() + ["--bind", str(home), "/home/agent", "--bind", str(tree), "/home/agent/work"] + rf.GO_ENV + [
        "--setenv", "HOME", "/home/agent", "--setenv", "PATH", rf.GO_PATH, "--chdir", "/home/agent/work", "--", "go"] + args
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        return "timeout"
results = {}
for run in runs:
    name = Path(run).name; src = Path(run) / "work"
    cands = []
    for p in sorted(src.rglob("*.go")):
        rel = p.relative_to(src).as_posix()
        if rel.endswith("_test.go"): continue
        old = (base / rel).read_text().splitlines() if (base / rel).exists() else []
        d = subprocess.run(["diff", "--new-line-format=%dn\n", "--old-line-format=", "--unchanged-line-format=",
                            str(base / rel) if old else "/dev/null", str(p)], capture_output=True, text=True).stdout.split()
        lines = p.read_text().splitlines()
        for n in map(int, d):
            t = lines[n - 1]; s = t.strip()
            if re.search(r"\[i\].*\[j\]", t): continue  # sort comparators: a flipped tie on unique keys is equivalent
            if not s or s.startswith("//") or s.startswith("import") or '"' in s and re.match(r'^\s*"', t): continue
            for pat, rep in OPS:
                if re.search(pat, t.split("//")[0]):
                    cands.append((rel, n, pat, rep)); break
    step = max(1, len(cands) / cap); pick = [cands[int(i * step)] for i in range(min(cap, len(cands)))]
    tree = MUT / name
    if tree.exists(): shutil.rmtree(tree)
    shutil.copytree(src, tree, symlinks=True)
    base_rc = sandbox_go(tree, ["test", "-count=1", "./..."], 600)
    r = {"candidates": len(cands), "baseline_test_rc": base_rc, "killed": 0, "survived": 0, "nonviable": 0, "survivors": []}
    for rel, n, pat, rep in pick:
        f = tree / rel; orig = f.read_text(); lines = orig.splitlines(keepends=True)
        code, sep, com = lines[n - 1].partition("//")
        lines[n - 1] = re.sub(pat, rep, code, count=1) + sep + com
        f.write_text("".join(lines))
        if sandbox_go(tree, ["build", "./..."]) != 0:
            r["nonviable"] += 1
        else:
            rc = sandbox_go(tree, ["test", "-count=1", "./..."])
            if rc == 0:
                r["survived"] += 1; r["survivors"].append(f"{rel}:{n} {lines[n-1].strip()[:90]}")
            else:
                r["killed"] += 1
        f.write_text(orig)
    viable = r["killed"] + r["survived"]
    r["score"] = round(r["killed"] / viable, 3) if viable else None
    results[name] = r; print(name, json.dumps({k: v for k, v in r.items() if k != "survivors"}), flush=True)
    shutil.rmtree(tree)
    out.write_text(json.dumps(results, indent=1))
print("MUTATION DONE", flush=True)
