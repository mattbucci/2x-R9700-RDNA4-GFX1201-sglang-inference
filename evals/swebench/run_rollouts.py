#!/usr/bin/env python3
"""SWE-bench Lite rollout driver — opencode agent against local SGLang.

Phase 1: agent rollout only. For each instance:
  1. clone <repo> at <base_commit> into a temp worktree
  2. invoke `opencode run --dir <worktree> --model sglang/<name> ...` with the
     problem statement
  3. capture `git diff` as the prediction patch
  4. write predictions/<instance_id>.diff and append to predictions.jsonl

Phase 2 (separate, when Docker is available): score predictions.jsonl via the
official SWE-bench harness.

Usage:
    python evals/swebench/run_rollouts.py --model sglang/coder-reap-25b \\
        --instances 3 --out evals/swebench/runs/coder-reap-25b-smoke

    # Full Lite (300):
    python evals/swebench/run_rollouts.py --model sglang/coder-reap-25b \\
        --out evals/swebench/runs/coder-reap-25b-lite
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from patch_clean import clean_capture
from workdirs import (NAMED_BRIDGE_SOCK, NEUTRAL_BRIDGE_SOCK, NEUTRAL_COMMIT_MSG, NEUTRAL_ROOT,
                      container_dir, neutral_slug)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="opencode model id, e.g. sglang/coder-reap-25b")
    p.add_argument("--dataset", default="princeton-nlp/SWE-bench_Lite",
                   help="HF dataset id (Lite=300, Verified=500)")
    p.add_argument("--split", default="test")
    p.add_argument("--instances", type=int, default=0,
                   help="Limit to first N instances (0 = all)")
    p.add_argument("--instance-ids", nargs="*", default=None,
                   help="Specific instance IDs to run (overrides --instances)")
    p.add_argument("--out", required=True, help="Output dir for predictions + logs")
    p.add_argument("--timeout", type=int, default=600,
                   help="Per-instance opencode timeout (seconds)")
    p.add_argument("--workdir", default=os.environ.get("SWEBENCH_WORKDIR", "/tmp/swebench-work"),
                   help="Where to clone task repos")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip instances that already have a prediction")
    p.add_argument("--server-url", default="http://127.0.0.1:23334",
                   help="SGLang server base URL (used for preflight)")
    p.add_argument("--served-name", default=None,
                   help="Served model name on the server (defaults to model id after slash)")
    p.add_argument("--max-empty-streak", type=int, default=10,
                   help="Abort if this many consecutive instances produce empty diffs")
    p.add_argument("--venvdir", default=os.environ.get("SWEBENCH_VENVDIR", "/tmp/swebench-venvs"),
                   help="Where to cache per-instance uv venvs (shared with score_local)")
    p.add_argument("--no-venv", action="store_true",
                   help="Skip pre-rollout venv setup — agent runs read-edit-pray "
                        "without a working test loop. Compatible with v1 runs.")
    p.add_argument("--scaffold", default="opencode",
                   choices=["opencode", "opencode-dcp", "little-coder", "little-coder-rtk", "claw-code", "omp", "prime", "dcode"],  # claw-code deprecated (unmaintained; kept for reproducing historical cells)
                   help="Coding-agent scaffold to drive (host-side, no docker)")
    p.add_argument("--shard", default=None,
                   help="K/N: process only instances where index%%N==K (for concurrent "
                        "rollouts against one server). Writes predictions.K_N.jsonl.")
    p.add_argument("--no-sandbox", action="store_true",
                   help="Run scaffolds on the host network with the whole work root visible "
                        "(the v2 bakeoff configuration; leaks the upstream fix via web tools, "
                        "pip/PyPI and sibling work trees). Default: sandbox.sh per instance.")
    p.add_argument("--docker", action="store_true",
                   help="Run each scaffold inside the official SWE-bench instance image "
                        "(sweb.eval.x86_64.<iid>) with the scaffold toolchain bind-mounted, no "
                        "network except the server bridge, and the image's own testbed env "
                        "(the environment score_docker.py scores in). Replaces ensure_repo + "
                        "the uv venv + sandbox.sh; see docker_sandbox.sh.")
    p.add_argument("--neutral-cues", action="store_true",
                   help="(--docker only) Hide the harness-owned benchmark cues from the agent: the "
                        "work tree lives at /work/repo-<hash of the instance id> instead of "
                        "/data/swebench-work/<iid>, the base commit is 'Import source tree', the "
                        "bridge socket, the sandbox scripts and every per-instance bind-mount "
                        "source carry no 'swebench' or instance id (they show in "
                        "/proc/self/mountinfo). A methodology change: never flip it inside a "
                        "lane. Rows record work_dir + neutral_cues; the audits resolve both layouts.")
    p.add_argument("--claw-bin",
                   default=os.path.expanduser("~/.local/bin/claw"),
                   help="Path to the built claw binary (for --scaffold claw-code)")
    return p.parse_args()


def preflight_canary(server_url: str, served_name: str) -> tuple[bool, str]:
    """Send a chat request that mimics opencode's wire format — assistant turn
    with prior tool_calls (arguments as JSON string per OpenAI spec) — to catch
    chat-template bugs BEFORE burning hours on rollouts.
    """
    import urllib.request
    payload = {
        "model": served_name,
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "1", "type": "function",
                             "function": {"name": "glob",
                                          "arguments": '{"pattern": "**/*.py"}'}}]},
            {"role": "tool", "tool_call_id": "1", "content": "a.py\nb.py"},
            {"role": "user", "content": "continue"},
        ],
        "max_tokens": 30,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{server_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        # 150s (was 30s): thinking models (qwen3.6 dense/MoE) spend the whole canary turn on a
        # reasoning trace before first content token; 30s timed out -> 12 retries -> 0/0 cell
        # (qwen36-27b-fp8 @256K, 2026-06-27). FP8 dense decode is ~15 tok/s, so a canary can take 1-2 min.
        with urllib.request.urlopen(req, timeout=150) as r:
            body = json.loads(r.read())
            if "choices" in body and body["choices"]:
                content = body["choices"][0]["message"].get("content") or ""
                return True, f"OK ({len(content)}B content)"
            return False, f"unexpected response: {body!r}"
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read())["message"]
        except Exception:
            err = str(e)
        return False, f"{e.code}: {err}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def load_dataset(dataset_id: str, split: str):
    from datasets import load_dataset
    return load_dataset(dataset_id, split=split)


def ensure_repo(repo: str, base_commit: str, work_root: Path, instance_id: str) -> Path:
    """Materialise <repo> at <base_commit> into work_root/<instance_id>. Idempotent.

    Uses a shared bare mirror at work_root/.mirrors/<repo> to avoid re-fetching
    the same repo across instances of the same project.

    The work tree is built with `git init` + `git fetch <mirror> <base_commit>`
    rather than `git clone` + `git checkout`: a clone carries every branch, tag
    and remote ref of the mirror, i.e. the upstream *fix* for the task (as
    `origin/main`, `stable/x.y.x`, release tags, and the objects behind them).
    The v2 bakeoff transcripts show scaffolds reading it (`git log --all`,
    `git show origin/main:<file>`, `git show <future sha>`); see
    audit_git_peek.py. Fetching by sha leaves exactly HEAD's ancestry: no refs,
    no remote, and no unreachable objects for a future hash to resolve against.
    """
    mirror = work_root / ".mirrors" / repo.replace("/", "__")
    inst_dir = work_root / instance_id

    # Serialize mirror creation across concurrent shards with a per-repo file lock: two
    # shards racing `git clone --bare` into the same mirror leave it half-built, and the
    # later fetch fails with exit 128. Fetch-from-mirror (below) is read-only on the
    # mirror, so it runs safely concurrent once the mirror exists.
    import fcntl
    mirror.parent.mkdir(parents=True, exist_ok=True)
    with open(str(mirror) + ".lock", "w") as _lk:
        fcntl.flock(_lk, fcntl.LOCK_EX)
        if not mirror.exists():
            subprocess.run(
                ["git", "clone", "--bare", f"https://github.com/{repo}.git", str(mirror)],
                check=True,
            )
        # Fetching an arbitrary sha (not a ref tip) from the mirror needs this.
        subprocess.run(["git", "-C", str(mirror), "config", "uploadpack.allowAnySHA1InWant", "true"],
                       check=True)

    if inst_dir.exists():
        # Rename-then-delete: rmtree on a tmpfs entry can SIGSEGV the process
        # (observed at django__django-11797 — kernel corruption left invisible
        # entries that ls/find skip but rmdir/rm refuse). Renaming gets the
        # path out of the way so the fetch succeeds even if cleanup fails; the
        # orphaned trash dir gets reaped on next reboot.
        trash = inst_dir.with_name(inst_dir.name + f".trash.{int(time.time())}")
        try:
            inst_dir.rename(trash)
        except OSError:
            pass
        try:
            shutil.rmtree(trash, ignore_errors=True)
        except Exception:
            pass
        # Belt and suspenders: if rename failed and the dir still exists, abort.
        if inst_dir.exists():
            raise RuntimeError(f"could not clear {inst_dir}; tmpfs corruption?")
    quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "init", "-q", str(inst_dir)], check=True, **quiet)
    subprocess.run(["git", "fetch", "-q", "--no-tags", str(mirror), base_commit], cwd=inst_dir, check=True, **quiet)
    subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=inst_dir, check=True, **quiet)
    subprocess.run(["git", "config", "user.email", "eval@local"], cwd=inst_dir, check=True)
    subprocess.run(["git", "config", "user.name", "eval"], cwd=inst_dir, check=True)
    refs = subprocess.run(["git", "for-each-ref"], cwd=inst_dir, capture_output=True, text=True).stdout.strip()
    if refs:
        raise RuntimeError(f"{inst_dir} has refs beyond HEAD after fetch-by-sha: {refs[:200]}")
    return inst_dir


PROMPT_TEMPLATE = """\
You are working on a GitHub issue in this repository.

The repo is already installed in editable mode in a virtual environment that
is active on your PATH. You can run `pytest` and `python -c "..."` to verify
imports, exercise edge cases, and re-run tests after each edit. Use this:
write a fix, run the relevant tests, observe failures, refine until green.

Read the problem carefully, locate the relevant code, and write the minimal
patch that fixes the bug. Do not modify tests. Do not add new files unless
strictly required. When you're confident the fix is correct AND the tests
exercise it correctly, stop — your final state will be captured as a `git diff`.

# Problem

{problem_statement}

# Hints (optional, may be empty)

{hints}
"""

# Docker mode: the image's testbed env is the project's own test environment. It has pytest
# only where the project uses pytest (django's does not -- its tests run through
# `tests/runtests.py`), so the prompt must not promise `pytest` on every instance.
PROMPT_TEMPLATE_IMAGE = """\
You are working on a GitHub issue in this repository.

The repo is already installed in editable mode in its test environment, which
is active on your PATH: `python -c "..."` and the project's own test runner
(`pytest` for projects that use it) work. Use this: write a fix, run the
relevant tests, observe failures, refine until green.

Read the problem carefully, locate the relevant code, and write the minimal
patch that fixes the bug. Do not modify tests. Do not add new files unless
strictly required. When you're confident the fix is correct AND the tests
exercise it correctly, stop — your final state will be captured as a `git diff`.

# Problem

{problem_statement}

# Hints (optional, may be empty)

{hints}
"""

PROMPT_NO_VENV = """\
You are working on a GitHub issue in this repository. The repo's dependencies
could NOT be installed locally, so `pytest` and `import` will not work — you
must reason about correctness from the source alone. Read the problem
carefully, locate the relevant code, and write the minimal patch that fixes
the bug. Do not modify tests. Do not add new files unless strictly required.
When you're confident the fix is correct, stop — your final state will be
captured as a `git diff`.

# Problem

{problem_statement}

# Hints (optional, may be empty)

{hints}
"""


def _base_env(extra_env: dict[str, str] | None, scaffold_env: dict[str, str] | None = None) -> dict:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.npm-global/bin:{env.get('PATH','')}"
    if extra_env:
        # PATH from extra_env (venv/bin) goes BEFORE npm-global (and host /usr/bin)
        # so the model's `pytest`/`python` resolves to the venv-installed
        # versions during its tool calls.
        venv_path = extra_env.get("PATH")
        if venv_path:
            env["PATH"] = venv_path + ":" + env["PATH"]
        for k, v in extra_env.items():
            if k != "PATH":
                env[k] = v
    if scaffold_env:
        env.update(scaffold_env)
    return env


# Per-instance sandbox context, set by main() before each scaffold launch when
# --sandbox is on (the default): {"inst_dir", "venv_dir", "bridge_sock", "port"}.
# _popen_agent wraps the scaffold command in sandbox.sh (bubblewrap: no network
# except the unix-socket bridge to the server, no view of other work trees or
# the repo mirrors). See sandbox.sh and audit_git_peek.py for why.
SANDBOX: dict | None = None
_BRIDGE: subprocess.Popen | None = None


def _start_bridge(server_url: str, target_url: str | None = None,
                  sock_name: str = "swebench-bridge") -> tuple[Path, int]:
    """Host-side half of the sandbox network bridge: a unix socket forwarded to the
    server's TCP port. Returns (socket path, port). Lives for the run."""
    global _BRIDGE
    import atexit
    from urllib.parse import urlparse
    u = urlparse(server_url)
    port = u.port or 80
    t = urlparse(target_url or server_url)  # host side of the bridge (see SWEBENCH_HOST_SERVER_URL)
    # unix socket paths are capped at ~107 bytes: keep it in the runtime dir, not `out`
    sock = Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()) / f"{sock_name}-{os.getpid()}.sock"
    sock.unlink(missing_ok=True)
    def _die_with_parent():
        # atexit does not run when this process is SIGKILLed (an aborted lane left a socat
        # listening on a dead run's socket for 8 h, 2026-09-19); ask the kernel instead.
        try:
            import ctypes
            ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, 15)  # PR_SET_PDEATHSIG, SIGTERM
        except Exception:
            pass

    _BRIDGE = subprocess.Popen(
        ["socat", f"UNIX-LISTEN:{sock},fork,unlink-early", f"TCP4:{t.hostname}:{t.port or 80}"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        preexec_fn=_die_with_parent,
    )
    for _ in range(50):
        if sock.exists():
            break
        time.sleep(0.1)
    if not sock.exists():
        raise RuntimeError("sandbox bridge socket did not appear; is socat installed?")

    def _stop():
        if _BRIDGE and _BRIDGE.poll() is None:
            _BRIDGE.kill()
        sock.unlink(missing_ok=True)
    atexit.register(_stop)
    return sock, port


def _sandboxed(cmd: list) -> list:
    if not SANDBOX:
        return cmd
    return [str(Path(__file__).resolve().parent / "sandbox.sh"),
            str(SANDBOX["inst_dir"]), str(SANDBOX.get("venv_dir") or "-"),
            str(SANDBOX["bridge_sock"]), str(SANDBOX["port"]), "--", *cmd]


# Docker rollout mode (--docker): {"bridge_sock", "port", "uid", "gid", "user", "out"} for the
# run, plus per instance {"iid", "image", "name", "out_dir"}. The scaffold runs inside the
# official SWE-bench instance image under docker_sandbox.sh; see that script for the
# contract (work tree at the audited path, fresh git, bridge, host uid, /out/model.diff).
DOCKER: dict | None = None
DOCKER_IMAGE_PREFIX = "sweb.eval.x86_64."
# Portable toolchain root. --neutral-cues mounts the same files from /data/rollout-toolchain
# (a `cp -al` hardlink mirror, verified in the preflight) because bind-mount sources show in
# the container's /proc/self/mountinfo; the named layout keeps the original path.
DOCKER_TOOLCHAIN = Path("/data/swebench-toolchain")
DOCKER_TOOLCHAIN_NEUTRAL = Path("/data/rollout-toolchain")
DOCKER_NODE_DIR = DOCKER_TOOLCHAIN / "node-v26.2.0-linux-x64"  # glibc 2.28 build; the host node needs 2.43
# Static ripgrep for the containers (the images have none; the host build needs glibc 2.39).
# dcode's grep tool and opencode's grep look for `rg` on PATH; bash tool calls may too.
DOCKER_RG = DOCKER_TOOLCHAIN / "ripgrep-15.2.0-x86_64-unknown-linux-musl/rg"
# Host-side grace on top of the in-container `timeout`: image start + prep (~5 s) + diff capture.
DOCKER_GRACE = 120
# In-container work root (docker_sandbox.sh moves the image's /testbed under it). Fixed
# regardless of --workdir: the audits key sessions on this path, and every scaffold that
# takes the tree on its command line (opencode --dir) must see the container path.
# Under --neutral-cues the tree lives at workdirs.container_dir(iid, neutral=True) instead
# (/work/repo-<hash>); both layouts resolve through workdirs.Resolver in the audits.
DOCKER_WORK_ROOT = Path("/data/swebench-work")
# --neutral-cues: per-instance host-side staging for the bind mounts whose source path the
# agent can read back from /proc/self/mountinfo (the /out dir, the prompt file, the sandbox
# scripts). The canonical out/docker/<iid> and logs/<iid>.prompt.md are still written; the
# container just mounts copies from <DOCKER_STAGE_ROOT>/<slug>/ and the results are copied
# back. Not under /tmp: a full /tmp already broke one cycle silently (rc 120 "complete").
DOCKER_STAGE_ROOT = Path("/data/rollout-stage")
CUE_RE = re.compile(r"swe.?bench", re.I)
# Harness-owned profile dirs (relative to $HOME; _ensure_lc_profile / _ensure_omp_profile
# write them). Their names carry the benchmark cue, so --neutral-cues generates the same
# profiles under the neutral names instead (_apply_neutral_names); omp's session store
# moves with its profile dir, and audit_git_peek.py reads both.
LC_PROFILE_REL = ".config/little-coder-swebench"
OMP_PROFILE_DIR = ".omp-swebench"  # PI_CONFIG_DIR semantics
NEUTRAL_PROFILE_NAMES = {".config/little-coder-swebench": ".config/little-coder-lane",
                         ".omp-swebench": ".omp-lane"}
# Everything the container sees of $HOME, per scaffold. Nothing else on the host is visible --
# in particular not ~/.cache/huggingface (the dataset with the gold patches), the repo checkout
# (runs/ holds the other lanes' patches), /data/swebench-work (sibling trees) or ~/.secrets.
DOCKER_MOUNTS_RO_COMMON = [".npm-global", ".local/bin/rtk", ".local/bin/dcode", ".local/share/uv"]
# prime-agent 0.10.0 is upstream's Rust build (the TypeScript npm package ended at 0.9.8; the
# official installer removes it). Installed by hand from the verified release tarball under a
# cue-free absolute path, mounted read-only at that same path (no $HOME layout, no toolchain
# mirror needed). Its Python kernel venv lives in ~/.prime/agent/kernel-venv (rw `.prime`
# mount) on a uv-managed CPython from ~/.local/share/uv (ro common mount); the skills are
# synced into it on the host once (`prime-agent --prime-agent-bootstrap` + one run), so the
# network-less container needs neither uv nor PyPI.
# 0.10.1 (upstream stable 2026-10-26; sha256 21ec2191…) is staged beside 0.10.0 under /data/tools
# and is the default since 2026-10-26. The kernel venv is shared and was rebuilt by 0.10.1, so
# 0.10.0 no longer passes _check_prime_agent until re-bootstrapped (PRIME_AGENT_VERSION=0.10.0
# selects it; the preflight re-checks --version and the venv's origin against this value). The
# qwen38 v5 prime cell rolled 300/300 on 0.10.0; any Phase-4 re-roll row it still owes carries
# scaffold_pin prime-agent@0.10.1 and is recognisable by it.
PRIME_AGENT_VERSION = os.environ.get("PRIME_AGENT_VERSION", "0.10.1")
PRIME_AGENT_DIR = Path(f"/data/tools/prime-agent-{PRIME_AGENT_VERSION}")
PRIME_AGENT_BIN = PRIME_AGENT_DIR / "bin/prime-agent"
PRIME_KERNEL_VENV = Path.home() / ".prime/agent/kernel-venv"
# oh-my-pi (omp) is the standalone linux-x64 release binary, sha256-pinned to the 3090 rig's
# vendored copy (evals/swebench/vendor_omp.sh there; HF mirror mattbucci/swebench-scaffold-vendor)
# so both rigs run the omp cell at one pin. Staged by hand under a cue-free absolute path and
# mounted read-only there; the host's own ~/.local/bin/omp (18.0.11, the superseded v5 omp cell)
# is no longer mounted. Version goes into every prediction row as `scaffold_pin`.
OMP_VERSION = "18.12.2"
OMP_DIR = Path(f"/data/tools/omp-{OMP_VERSION}")
OMP_BIN = OMP_DIR / "omp"
SCAFFOLD_PIN: str | None = None  # "<scaffold>@<version>" set by the scaffold preflight, written per row
DOCKER_MOUNTS_ABS_RO = {"prime": [PRIME_AGENT_DIR], "omp": [OMP_DIR]}  # scaffold -> absolute ro mounts
DOCKER_MOUNTS = {  # scaffold -> (ro, rw), relative to $HOME
    "opencode": ([".config/opencode"],
                 [".local/share/opencode", ".cache/opencode", ".local/state/opencode"]),
    "opencode-dcp": ([".config/opencode", ".config/opencode-dcp-lane"],
                     [".local/share/opencode", ".cache/opencode", ".local/state/opencode"]),
    "little-coder": ([LC_PROFILE_REL],
                     [".pi", ".little-coder", ".cache/little-coder"]),
    "little-coder-rtk": ([LC_PROFILE_REL, ".config/little-coder-rtk"],
                         [".pi", ".little-coder", ".cache/little-coder", ".local/share/rtk"]),
    "omp": ([], [OMP_PROFILE_DIR, ".omp"]),
    "prime": ([], [".prime"]),
    "dcode": ([], [".deepagents"]),
}
DOCKER_PATH = ("/opt/miniconda3/envs/testbed/bin:/opt/node/bin:{home}/.npm-global/bin:{home}/.local/bin:"
               "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")


def _docker_image(iid: str) -> str:
    return f"{DOCKER_IMAGE_PREFIX}{iid}:latest"


def _docker_image_present(image: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", image], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def _docker_rm(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _neutral_copy(src: Path, dst: Path) -> None:
    """Write `src` (a sandbox script) to `dst` with its comments, module docstring and the
    named-layout defaults removed, and refuse to produce a copy that still names the
    benchmark: the agent can `cat /sandbox/*` (one v3 session did), so under --neutral-cues
    the container gets this copy. Behaviour is unchanged -- the stripped defaults are dead
    code once WORK_DIR/BASE_COMMIT_MSG/BRIDGE_SOCK are set in the environment."""
    text = src.read_text()
    if src.suffix == ".py":
        import ast
        mod = ast.parse(text)
        if mod.body and isinstance(mod.body[0], ast.Expr) and isinstance(mod.body[0].value, ast.Constant) \
                and isinstance(mod.body[0].value.value, str):
            lines = text.splitlines(keepends=True)
            del lines[mod.body[0].lineno - 1:mod.body[0].end_lineno]
            text = "".join(lines)
    text = (text.replace("/data/swebench-work/$IID", NEUTRAL_ROOT + "$IID")
                .replace(NAMED_BRIDGE_SOCK, NEUTRAL_BRIDGE_SOCK)
                .replace("SWE-bench $IID base tree", NEUTRAL_COMMIT_MSG))
    lines = text.splitlines(keepends=True)
    kept = [ln for i, ln in enumerate(lines) if i == 0 or not ln.lstrip().startswith("#")]
    text = "".join(kept)
    if CUE_RE.search(text):
        hit = next(ln for ln in text.splitlines() if CUE_RE.search(ln))
        raise SystemExit(f"  PREFLIGHT FAILED: --neutral-cues copy of {src.name} still names the "
                         f"benchmark: {hit.strip()!r}")
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_text(text)
    tmp.chmod(src.stat().st_mode & 0o777)
    os.replace(tmp, dst)


def _apply_neutral_names() -> None:
    """--neutral-cues: point the harness-owned profile dirs (and the mounts that carry
    them) and the toolchain at their neutral names before any profile is written or
    mounted. The toolchain mirror must be the same files as the original (hardlinks):
    a re-extracted toolchain needs `rm -rf /data/rollout-toolchain && cp -al
    /data/swebench-toolchain /data/rollout-toolchain`."""
    global LC_PROFILE_REL, LC_PROFILE_DIR, OMP_PROFILE_DIR, DOCKER_NODE_DIR, DOCKER_RG
    LC_PROFILE_REL = NEUTRAL_PROFILE_NAMES[LC_PROFILE_REL]
    LC_PROFILE_DIR = Path.home() / LC_PROFILE_REL
    OMP_PROFILE_DIR = NEUTRAL_PROFILE_NAMES[OMP_PROFILE_DIR]
    for scaffold, (ro, rw) in DOCKER_MOUNTS.items():
        DOCKER_MOUNTS[scaffold] = ([NEUTRAL_PROFILE_NAMES.get(r, r) for r in ro],
                                   [NEUTRAL_PROFILE_NAMES.get(r, r) for r in rw])
    for named in (DOCKER_NODE_DIR / "bin/node", DOCKER_RG):
        mirror = DOCKER_TOOLCHAIN_NEUTRAL / named.relative_to(DOCKER_TOOLCHAIN)
        if not (mirror.exists() and (not named.exists() or os.path.samefile(named, mirror))):
            raise SystemExit(f"  PREFLIGHT FAILED: --neutral-cues needs {mirror} as a hardlink mirror of "
                             f"{named}: rm -rf {DOCKER_TOOLCHAIN_NEUTRAL} && cp -al {DOCKER_TOOLCHAIN} "
                             f"{DOCKER_TOOLCHAIN_NEUTRAL}")
    DOCKER_NODE_DIR = DOCKER_TOOLCHAIN_NEUTRAL / DOCKER_NODE_DIR.relative_to(DOCKER_TOOLCHAIN)
    DOCKER_RG = DOCKER_TOOLCHAIN_NEUTRAL / DOCKER_RG.relative_to(DOCKER_TOOLCHAIN)


def _dockerized(cmd: list, scaffold: str, scaffold_env: dict[str, str] | None, timeout: int,
                prompt_file: Path | None = None) -> list:
    """Wrap a scaffold command in `docker run` for the current DOCKER instance context.
    `prompt_file` is mounted at /sandbox/prompt.md; docker_sandbox.sh feeds it to the
    scaffold on stdin (see _launch). Under --neutral-cues the per-instance mounts come
    from the staging dir (see DOCKER_STAGE_ROOT) and the script gets WORK_DIR,
    BASE_COMMIT_MSG and BRIDGE_SOCK in its environment plus the slug as its id argument."""
    d = DOCKER
    home = Path.home()
    ro, rw = DOCKER_MOUNTS[scaffold]
    argv = ["docker", "run", "--rm", "--init", "--network", "none", "--name", d["name"],
            "--label", "swebench-rollout=1"]
    # A model-written program can allocate without bound (a sympy run reached 48 GB and the host
    # OOM killer fired next to the serving process). Cap each container; empty disables.
    mem = os.environ.get("SWE_DOCKER_MEMORY", "12g")
    if mem:
        argv += ["--memory", mem, "--memory-swap", mem]
    env = {"HOME": str(home), "USER": d["user"], "LOGNAME": d["user"], "LANG": "C.UTF-8",
           "TERM": "dumb", "PATH": DOCKER_PATH.format(home=home),
           "CONDA_PREFIX": "/opt/miniconda3/envs/testbed", "CONDA_DEFAULT_ENV": "testbed",
           "DO_NOT_TRACK": "1"}
    for k, v in (scaffold_env or {}).items():
        if k != "PATH":
            env[k] = v
    neutral = d.get("neutral", False)
    sock_in = NEUTRAL_BRIDGE_SOCK if neutral else NAMED_BRIDGE_SOCK
    if neutral:
        env.update({"WORK_DIR": d["work_dir"], "BASE_COMMIT_MSG": NEUTRAL_COMMIT_MSG,
                    "BRIDGE_SOCK": sock_in})
    for k, v in env.items():
        argv += ["-e", f"{k}={v}"]
    for rel in DOCKER_MOUNTS_RO_COMMON + ro:
        hp = home / rel
        if hp.exists():
            argv += ["-v", f"{hp}:{hp}:ro"]
    for rel in rw:
        hp = home / rel
        hp.mkdir(parents=True, exist_ok=True)
        argv += ["-v", f"{hp}:{hp}"]
    for hp in DOCKER_MOUNTS_ABS_RO.get(scaffold, []):
        argv += ["-v", f"{hp}:{hp}:ro"]
    here = Path(__file__).resolve().parent
    scripts = d.get("stage") or here  # neutral: stripped copies in the staging dir
    out_mount = d["stage"] / "out" if neutral else d["out_dir"]
    argv += ["-v", f"{DOCKER_NODE_DIR}:/opt/node:ro",
             "-v", f"{DOCKER_RG}:/usr/local/bin/rg:ro",
             "-v", f"{scripts / 'docker_sandbox.sh'}:/sandbox/docker_sandbox.sh:ro",
             "-v", f"{scripts / 'docker_bridge.py'}:/sandbox/docker_bridge.py:ro",
             "-v", f"{d['bridge_sock']}:{sock_in}",
             "-v", f"{out_mount}:/out"]
    if prompt_file is not None:
        if neutral:
            staged = d["stage"] / "prompt.md"
            shutil.copyfile(prompt_file, staged)
            prompt_file = staged
        argv += ["-v", f"{prompt_file}:/sandbox/prompt.md:ro"]
    argv += [d["image"], "bash", "/sandbox/docker_sandbox.sh",
             str(d["uid"]), str(d["gid"]), d["user"], d["arg_id"], str(d["port"]), str(timeout),
             "--", *[str(c) for c in cmd]]
    return argv


def _launch(cmd: list, cwd, scaffold: str, scaffold_env: dict[str, str] | None,
            extra_env: dict[str, str] | None, timeout: int, log_path: Path,
            prompt: str | None = None) -> tuple[int, str, str]:
    """Run a scaffold command on the host (sandbox.sh when SANDBOX) or, under --docker, inside
    the instance image. In docker mode the host environment is not inherited: the container
    gets PATH/HOME/CONDA_* from _dockerized plus the scaffold's own variables.

    `prompt` goes to the scaffold on stdin (written to logs/<iid>.prompt.md; on the host
    it is the child's stdin, in docker mode docker_sandbox.sh redirects it), never on argv.
    Every scaffold in the matrix reads a piped stdin as the message when no positional
    message is given (opencode `run`, pi/little-coder/omp/prime print mode, dcode headless).
    Two reasons, both found 2026-09-19: (1) argv is visible to the agent's own shell, and
    the issue text is part of the prompt -- django-11422's agent ran `pkill -f "manage.py
    runserver"`, a phrase from the issue, and killed its own scaffold, the in-container
    `timeout` and the sandbox script (rc 143, no diff; the same instance died the same way
    in the v2 opencode-dcp lane); (2) opencode 1.18.25 `run` re-quotes a positional message
    that contains spaces (`"..."` with every inner `"` backslash-escaped) before sending
    it, so every opencode/opencode-dcp session through the fifth v3 start saw the task
    wrapped in quotes with `\"` in its code snippets (176/300 issues contain a `"`). The
    stdin path is verbatim in both scaffolds (the pi family and dcode trim whitespace)."""
    prompt_file = None
    if prompt is not None:
        prompt_file = log_path.with_suffix(".prompt.md")
        prompt_file.write_text(prompt)
    if DOCKER:
        return _popen_agent(_dockerized(cmd, scaffold, scaffold_env, timeout, prompt_file), None,
                            os.environ.copy(), timeout + DOCKER_GRACE, log_path,
                            prompt_file=prompt_file, docker_stdin=True)
    return _popen_agent(cmd, cwd, _base_env(extra_env, scaffold_env), timeout, log_path,
                        prompt_file=prompt_file)


def _popen_agent(cmd: list, cwd, env: dict, timeout: int, log_path: Path,
                 prompt_file: Path | None = None, docker_stdin: bool = False) -> tuple[int, str, str]:
    """Shared agent invocation: fresh process group so SIGKILL on timeout reaps the
    Node/Rust children too (default subprocess kill leaves them dangling — observed at
    instance 23 where the parent died but a child kept the rollout stalled).
    Under --docker the in-container `timeout` is the agent's budget and this timeout is
    the outer bound (+DOCKER_GRACE); on expiry the container is killed by name, since
    killing the `docker run` client alone leaves it running."""
    cmd = _sandboxed(cmd)
    t0 = time.time()
    # stdin must never be a TTY/inherited: the node CLIs (opencode, little-coder) wait for
    # interactive input when stdout is a pipe and stdin is a TTY, hanging the whole rollout
    # to timeout with no edits. The prompt file (EOF right after the text) or /dev/null both
    # give a one-shot run. In docker mode the container reads the mounted prompt itself
    # (docker_sandbox.sh), so the `docker run` client keeps /dev/null.
    stdin = subprocess.DEVNULL
    if prompt_file is not None and not docker_stdin:
        stdin = open(prompt_file, "rb")
    proc = subprocess.Popen(
        cmd, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, cwd=cwd, env=env, start_new_session=True,
    )
    if stdin is not subprocess.DEVNULL:
        stdin.close()
    prompt_line = (f"# prompt {prompt_file} (stdin{', via /sandbox/prompt.md' if docker_stdin else ''})\n"
                   if prompt_file is not None else "# prompt on argv\n")
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        rc = proc.returncode
        elapsed = time.time() - t0
        log_path.write_text(
            f"# command\n{' '.join(str(c) for c in cmd)}\n{prompt_line}"
            f"# sandbox {'docker' if DOCKER else 'on' if SANDBOX else 'off'}\n# elapsed {elapsed:.1f}s\n"
            f"# returncode {rc}\n# stdout\n{stdout}\n# stderr\n{stderr}\n"
        )
        return rc, stdout, stderr
    except subprocess.TimeoutExpired:
        if DOCKER:
            _docker_rm(DOCKER["name"])
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            stdout, stderr = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        log_path.write_text(f"# TIMEOUT after {timeout}s (process group SIGKILLed)\n# stdout\n{stdout}\n# stderr\n{stderr}\n")
        return 124, stdout or "", stderr or ""


# Matrix-wide max_tokens on the wire (opencode limit.output, omp/prime/little-coder maxTokens;
# dcode is server-bound). 8192 through v2; 16384 for the first 27 v3 instances (2026-09-18/19),
# where 3 opencode sessions still ended on a `length` finish with an empty patch (the model
# thinks past 16K at xhigh; the 3090 rig saw 0/571 at 32768). 32000 from the 2026-09-19 v3
# restart: opencode and pi (prime) clamp anything above 32000 to 32000 on the wire (capture
# endpoint, 2026-09-19), so 32000 is the largest value every scaffold sends verbatim. The
# per-instance timeout (1800 s) stays the outer bound, so a turn that would have been a
# `length` finish now ends as a timeout with whatever edits were made.
OUTPUT_BUDGET = 32000
OPENCODE_OUTPUT_LIMIT = OUTPUT_BUDGET
# opencode's `limit.context` is its compaction/overflow budget; the other scaffolds declare
# the served window (262144) in their harness-owned profiles. opencode ran at 200000 through
# the fourth v3 start (2026-09-19); 262144 from the Docker-mode start.
OPENCODE_CONTEXT_LIMIT = 262144


def _check_opencode_limits(served: str, dcp: bool) -> str:
    """opencode has no harness-owned profile: its `limit.output` is the `max_tokens` on the wire and
    covers thinking + answer. At 8192 a `length` finish at xhigh ended the session with no tool call
    and an empty patch (26/300 v2 sessions; 4/20 in the first v3 start, 2026-09-18). Refuse to start
    a lane whose config differs from the matrix cap — fix it before the lane, never mid-lane.
    opencode merges the user config with OPENCODE_CONFIG_DIR, so the dcp lane must match in both."""
    cfgs = [Path.home() / ".config/opencode/opencode.json"]
    if dcp:
        cfgs.append(Path.home() / ".config/opencode-dcp-lane/opencode/opencode.json")
    for cfg in cfgs:
        models = json.loads(cfg.read_text())["provider"]["sglang"]["models"]
        lim = models.get(served, {}).get("limit", {})
        if lim.get("output") != OPENCODE_OUTPUT_LIMIT or lim.get("context") != OPENCODE_CONTEXT_LIMIT:
            raise SystemExit(f"  PREFLIGHT FAILED: {cfg} {served} limit={lim} "
                             f"(need context {OPENCODE_CONTEXT_LIMIT} output {OPENCODE_OUTPUT_LIMIT}) "
                             f"— refusing to start rollout")
    return (f"opencode {served} limit.context {OPENCODE_CONTEXT_LIMIT} limit.output "
            f"{OPENCODE_OUTPUT_LIMIT} in {len(cfgs)} config(s)")


def run_opencode(model: str, repo_dir: Path, prompt: str, timeout: int, log_path: Path,
                 extra_env: dict[str, str] | None = None,
                 dcp: bool = False) -> tuple[int, str, str]:
    # NB: no `--format json` — it deadlocks on long multi-turn sessions under the
    # subprocess pipe (simple tasks are fine, real SWE-bench rollouts hang >900s with
    # no edits). The diff is captured from git, not opencode stdout, so plain mode is fine.
    # The task itself arrives on stdin (see _launch): no positional message.
    cmd = ["opencode", "run", "--dir", str(repo_dir), "--model", model,
           "--dangerously-skip-permissions"]
    scaffold_env = None
    if dcp:
        # opencode-dcp lane: same opencode binary, but OPENCODE_CONFIG_DIR points
        # at a lane-owned config (provider copy + the @tarquinen/opencode-dcp
        # plugin installed 2026-08-30, v3.1.15) so dynamic context pruning is
        # active only in this lane and the plain-opencode cell stays untouched.
        scaffold_env = {"OPENCODE_CONFIG_DIR":
                        str(Path.home() / ".config/opencode-dcp-lane/opencode")}
    return _launch(cmd, None, "opencode-dcp" if dcp else "opencode", scaffold_env, extra_env,
                   timeout, log_path, prompt=prompt)


RTK_EXT_DIR = Path.home() / ".config" / "little-coder-rtk"


def _ensure_rtk_extension() -> Path:
    """Regenerate the harness-owned rtk Pi extension (~/.config/little-coder-rtk/rtk.ts)
    from the installed rtk binary so extension and binary never version-skew.
    `rtk init -g --agent pi` writes $HOME/.pi/agent/extensions/rtk.ts; run it against a
    throwaway HOME and copy the result out. Verified 2026-08-30 with rtk 0.46.0 +
    little-coder 1.19.0 (--extension <path> loads it; `rtk gain -H` records rewrites)."""
    ext = RTK_EXT_DIR / "rtk.ts"
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["rtk", "init", "-g", "--agent", "pi"],
                       env={**os.environ, "HOME": td},
                       check=True, capture_output=True, timeout=60)
        src = Path(td) / ".pi" / "agent" / "extensions" / "rtk.ts"
        RTK_EXT_DIR.mkdir(parents=True, exist_ok=True)
        ext.write_text(src.read_text())
    return ext


LC_PROFILE_DIR = Path.home() / LC_PROFILE_REL  # harness-owned; see _apply_neutral_names


def _check_omp(neutral: bool) -> str:
    """omp lane preflight: the pinned standalone binary answers --version with OMP_VERSION
    (a host-installed omp can be moved by its own updater — the pin is what the rows record),
    and under --neutral-cues its path names nothing benchmark-shaped (it is a bind-mount source)."""
    global SCAFFOLD_PIN
    if not OMP_BIN.exists():
        raise SystemExit(f"  PREFLIGHT FAILED: {OMP_BIN} missing (omp {OMP_VERSION} standalone linux-x64 "
                         f"release binary; stage it under {OMP_DIR}, sha256 per the 3090's vendor_omp.sh)")
    try:
        ver = subprocess.run([str(OMP_BIN), "--version"], capture_output=True, text=True, timeout=60,
                             env={**os.environ, "DO_NOT_TRACK": "1", "PI_CONFIG_DIR": OMP_PROFILE_DIR}).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SystemExit(f"  PREFLIGHT FAILED: {OMP_BIN} --version: {e!r}")
    if ver != f"omp/{OMP_VERSION}":
        raise SystemExit(f"  PREFLIGHT FAILED: omp --version {ver!r} != pinned omp/{OMP_VERSION}")
    if neutral and CUE_RE.search(str(OMP_DIR)):
        raise SystemExit(f"  PREFLIGHT FAILED: --neutral-cues, but the omp install path names the benchmark: {OMP_DIR}")
    SCAFFOLD_PIN = f"omp@{OMP_VERSION}"
    return f"{ver} at {OMP_BIN} (--no-title, config.yml title.refreshOnReplan=false); rows carry scaffold_pin={SCAFFOLD_PIN}"


def _check_prime_agent(neutral: bool) -> str:
    """prime lane preflight: the pinned Rust binary answers --version, its kernel
    venv exists (the container cannot build it), and under --neutral-cues
    nothing the agent can read back from its own install names the benchmark
    (the install path is a bind-mount source; the venv's dist-info records the
    skills' source paths)."""
    if not PRIME_AGENT_BIN.exists():
        raise SystemExit(f"  PREFLIGHT FAILED: {PRIME_AGENT_BIN} missing (prime-agent {PRIME_AGENT_VERSION} "
                         f"Rust build; stage the release tarball under {PRIME_AGENT_DIR})")
    try:
        ver = subprocess.run([str(PRIME_AGENT_BIN), "--version"], capture_output=True, text=True,
                             timeout=60, env={**os.environ, "DO_NOT_TRACK": "1"}).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SystemExit(f"  PREFLIGHT FAILED: {PRIME_AGENT_BIN} --version: {e!r}")
    if ver != PRIME_AGENT_VERSION:
        raise SystemExit(f"  PREFLIGHT FAILED: prime-agent --version {ver!r} != pinned {PRIME_AGENT_VERSION}")
    kernel_py = PRIME_KERNEL_VENV / "bin/python"
    if not kernel_py.exists():
        raise SystemExit(f"  PREFLIGHT FAILED: {kernel_py} missing — run `{PRIME_AGENT_BIN} --prime-agent-bootstrap` "
                         f"and one host print run so the skills are synced before a network-less lane")
    # The kernel venv is shared by every staged prime-agent version and is rebuilt by whichever
    # version bootstraps it; its runtime wheel records the install it came from. A lane must run
    # the version that synced the venv, with the skills present: the agent syncs skills at startup
    # over the network, which a --network none container cannot do (0.10.1 host bring-up
    # 2026-10-26: the first print run after a bootstrap cancelled every skill install at exit,
    # the second run installed them — run twice).
    site = list(PRIME_KERNEL_VENV.glob("lib/python*/site-packages"))
    runtime_url = [f for d in site for f in d.glob("prime_agent_runtime-*.dist-info/direct_url.json")]
    if not runtime_url or str(PRIME_AGENT_DIR) not in runtime_url[0].read_text(errors="replace"):
        raise SystemExit(f"  PREFLIGHT FAILED: kernel venv {PRIME_KERNEL_VENV} was not synced from {PRIME_AGENT_DIR} "
                         f"(prime_agent_runtime direct_url: {[str(f) for f in runtime_url]}) — bootstrap this version "
                         f"and run it twice on the host before the lane")
    installed = {p.name.split("-")[0].lower() for d in site for p in d.glob("*.dist-info")}
    skills = {"edit", "goal", "compact", "refine", "agent_message"}
    missing = sorted(s for s in skills if s not in installed)
    if missing:
        raise SystemExit(f"  PREFLIGHT FAILED: prime-agent skills not installed in the kernel venv: {missing} "
                         f"— a host print run after bootstrap must finish the skill sync (run it twice)")
    if neutral:
        bad = [str(p) for p in [PRIME_AGENT_DIR, kernel_py.resolve()] if CUE_RE.search(str(p))]
        bad += [str(f) for f in PRIME_KERNEL_VENV.glob("lib/python*/site-packages/*.dist-info/direct_url.json")
                if CUE_RE.search(f.read_text(errors="replace"))]
        if bad:
            raise SystemExit("  PREFLIGHT FAILED: --neutral-cues, but the prime-agent install names the benchmark: "
                             + ", ".join(bad))
    global SCAFFOLD_PIN
    SCAFFOLD_PIN = f"prime-agent@{ver}"
    return f"prime-agent {ver} at {PRIME_AGENT_BIN}, kernel venv {PRIME_KERNEL_VENV} (python -> {kernel_py.resolve()})"


def _check_responses_api(server_url: str, served: str) -> tuple[str, str]:
    """Resolve the model id dcode must send and prove /v1/responses works before its lane.

    dcode is the one scaffold on the Responses API (deepagents' built-in `openai` provider
    profile sets `use_responses_api=True` for every `openai:*` model; deepagents 0.7.10).
    Since SGLang v0.5.20 that endpoint validates `model` against the server's
    served_model_name (`OpenAIServingResponses._validate_model`, absent in v0.5.18;
    chat completions never checked), and the presets serve under the checkpoint path
    -- so `-M openai:qwen38` was a 404 "The model 'qwen38' does not exist" in 10 s,
    found in the 2026-09-19 Docker smoke. Take the id from /v1/models (the served name
    when the server advertises it, else the single advertised id) and run a function-tool
    request through the endpoint: a lane is refused unless it comes back `completed` with
    a `function_call` item, so an endpoint regression fails the preflight, not 300 cells.
    """
    import urllib.request
    with urllib.request.urlopen(f"{server_url.rstrip('/')}/v1/models", timeout=30) as r:
        ids = [m["id"] for m in json.load(r)["data"]]
    if served in ids:
        model_id = served
    elif len(ids) == 1:
        model_id = ids[0]
    else:
        raise SystemExit(f"  PREFLIGHT FAILED: {served} not in /v1/models {ids} — refusing to start rollout")
    payload = {
        "model": model_id,
        "input": "What is the weather in Paris right now? Use the get_weather tool.",
        "tools": [{"type": "function", "name": "get_weather", "description": "Get current weather",
                   "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                  "required": ["city"]}}],
        "max_output_tokens": 4000,
    }
    req = urllib.request.Request(f"{server_url.rstrip('/')}/v1/responses",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            body = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"  PREFLIGHT FAILED: /v1/responses model={model_id} -> {e.code}: "
                         f"{e.read()[:300]!r} — refusing to start rollout")
    kinds = [o.get("type") for o in body.get("output", [])]
    if body.get("status") != "completed" or "function_call" not in kinds:
        raise SystemExit(f"  PREFLIGHT FAILED: /v1/responses model={model_id} status={body.get('status')} "
                         f"output={kinds} (need completed + function_call) — refusing to start rollout")
    tok_with, tok_without = _responses_history_merge_tokens(server_url, model_id, payload, body)
    if tok_with is None or tok_with != tok_without:
        raise SystemExit(f"  PREFLIGHT FAILED: /v1/responses phase-tagged history splits the assistant turn "
                         f"(usage.input_tokens with phase={tok_with}, without={tok_without}; patch 103 missing "
                         f"from the serving tree — 3090 qwen38 dcode v4 went 71% empty on this) — refusing to start rollout")
    cap_status, cap_tokens = _responses_output_cap(server_url, model_id)
    if cap_status != "incomplete" or cap_tokens is None or cap_tokens > 40:
        raise SystemExit(f"  PREFLIGHT FAILED: /v1/responses ignores max_output_tokens (16-token cap -> "
                         f"status={cap_status}, output_tokens={cap_tokens}; need incomplete, <=40) — dcode's "
                         f"--model-params max_tokens={OUTPUT_BUDGET} would not bind — refusing to start rollout")
    return model_id, (f"dcode /v1/responses model={model_id} status=completed output={kinds} "
                      f"usage={body.get('usage', {}).get('output_tokens')} out-tokens; "
                      f"history-merge input_tokens with/without phase {tok_with}/{tok_without}; "
                      f"max_output_tokens=16 probe -> {cap_status}/{cap_tokens} tokens (lane cap {OUTPUT_BUDGET})")


def _responses_output_cap(server_url: str, model_id: str) -> tuple:
    """Prove the server binds `max_output_tokens` on /v1/responses: a 16-token cap on a
    prompt that wants hundreds of tokens must come back `incomplete` (SGLang maps the
    `length` finish to that status) with usage.output_tokens at the cap. dcode relies on
    this field for its OUTPUT_BUDGET (run_dcode --model-params); the qwen38 v5 dcode cell
    of 2026-10-25 ran without it and walled 50% on single uncapped thinks."""
    import urllib.request
    payload = {"model": model_id, "max_output_tokens": 16,
               "input": "Write the integers from 1 to 500 separated by spaces, nothing else."}
    req = urllib.request.Request(f"{server_url.rstrip('/')}/v1/responses",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            body = json.loads(r.read())
    except Exception as e:  # noqa: BLE001 - any failure is a preflight failure
        return f"error:{e!r}"[:200], None
    return body.get("status"), (body.get("usage") or {}).get("output_tokens")


def _responses_history_merge_tokens(server_url: str, model_id: str, first_payload: dict,
                                    first_body: dict) -> tuple:
    """Wire-level check for patch 103 (3090 066): replay the canary's own output the way
    langchain-openai echoes it -- the `message` item keeps `phase: commentary`, the
    `function_call` item has none -- plus a `function_call_output`, once with `phase` and
    once stripped, and return both `usage.input_tokens`. Upstream v0.5.20 merges
    consecutive assistant items only when `phase` is equal, so the tagged history renders
    the announcement text and its own tool call as TWO assistant turns (~10 extra tokens
    per step) and the model learns in-context to end a turn after the announcement:
    the 3090's qwen38 dcode v4 cell closed 213/300 empty (191 on an announce-only final
    turn). Equal token counts prove the server renders both histories as one turn."""
    import urllib.request
    echo = [dict(o) for o in first_body.get("output", [])
            if o.get("type") in ("reasoning", "message", "function_call")]
    if not any(o.get("type") == "message" for o in echo):
        idx = next((i for i, o in enumerate(echo) if o.get("type") == "function_call"), len(echo))
        echo.insert(idx, {"type": "message", "role": "assistant", "id": "msg_preflight",
                          "phase": "commentary", "status": "completed",
                          "content": [{"type": "output_text", "text": "\n\n", "annotations": []}]})
    for o in echo:
        if o.get("type") == "message":
            o["phase"] = o.get("phase") or "commentary"
    call_ids = [o.get("call_id") for o in echo if o.get("type") == "function_call" and o.get("call_id")]
    hist = [{"role": "user", "content": first_payload["input"]}] + echo
    hist += [{"type": "function_call_output", "call_id": cid, "output": "Paris: 18C, overcast"}
             for cid in call_ids]
    hist += [{"role": "user", "content": "Thanks. Now the weather in Rome, same tool."}]

    def _input_tokens(items):
        pl = {"model": model_id, "input": items, "tools": first_payload["tools"],
              "tool_choice": "auto", "max_output_tokens": 16}
        req = urllib.request.Request(f"{server_url.rstrip('/')}/v1/responses",
                                     data=json.dumps(pl).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return (json.loads(r.read()).get("usage") or {}).get("input_tokens")
        except urllib.error.HTTPError as e:
            raise SystemExit(f"  PREFLIGHT FAILED: /v1/responses history replay -> {e.code}: "
                             f"{e.read()[:300]!r} — refusing to start rollout")

    stripped = [{k: v for k, v in o.items() if k != "phase"} for o in hist]
    return _input_tokens(hist), _input_tokens(stripped)


def _ensure_little_coder_profile(served: str, server_url: str) -> Path:
    """Write the harness-owned little-coder models.json and return its path.

    little-coder's packaged models.json only knows a few llama.cpp aliases, all
    declared 32768 ctx / 4096 max-out. An unknown id such as `llamacpp/<served>`
    goes through pi's buildFallbackModel(), which clones the provider's first
    entry -- so every lane before 2026-09-12 (qwen38 little-coder and
    little-coder-rtk, 3090 rig likewise) ran the agent with a 32K context budget
    and a 4K output cap: pi auto-compacted at ~32K (p99 prompt 32.6K vs 83-86K
    on the opencode lanes; 303 compaction resets in 300 instances). The
    llama-cpp-provider extension's startup probe cannot correct it either:
    SGLang has no /props and its /v1/models carries max_model_len, not n_ctx.

    The override file replaces the whole `llamacpp` provider (mergeProviders is
    per-provider), so the served id registers with the real window. Verified
    2026-09-12 with little-coder 0.83.0: `--list-models llamacpp` shows
    `qwen38 262.1K 16.4K`, and a --print request runs without the
    "custom model id" warning. Written under a harness-owned path and selected
    via LITTLE_CODER_MODELS_FILE so ~/.config/little-coder is untouched.

    Thinking: pi's `--thinking <level>` is clamped to the model's supported
    levels (pi-ai models.js clampThinkingLevel) and `xhigh`/`max` only count
    as supported when `thinkingLevelMap` names them -- without the map every
    `--thinking xhigh|high|max` reached the wire as `reasoning_effort: "high"`,
    which the Qwen3.8 template rejects (only xhigh|medium|low; verified on a
    capture endpoint 2026-09-13). The map below routes high/xhigh/max to the
    template's `xhigh` so run_little_coder's `--thinking xhigh` is sent verbatim.
    """
    LC_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    path = LC_PROFILE_DIR / "models.json"
    path.write_text(json.dumps({"providers": {"llamacpp": {
        "api": "openai-completions",
        "baseUrl": f"{server_url.rstrip('/')}/v1",
        # Literal value, not the env-var *name*: pi >=0.83 (little-coder 1.19.0) sends
        # apiKey verbatim as `Bearer <value>` (3090 finding 2026-09-19). "noop" matches
        # the LLAMACPP_API_KEY export; a secure-launch server needs the real key here.
        "apiKey": os.environ.get("SGLANG_API_KEY", "noop"),
        "models": [{
            "id": served,
            "name": f"{served} (SGLang local)",
            "reasoning": True,
            "input": ["text"],
            "contextWindow": 262144,
            "maxTokens": OUTPUT_BUDGET,
            "thinkingLevelMap": {"high": "xhigh", "xhigh": "xhigh", "max": "xhigh"},
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        }],
    }}}, indent=2))
    _ensure_little_coder_model_profile(served)
    return path


# little-coder profile for the served model, keyed `llamacpp/<served>` in the
# package's own .pi/settings.json (see _ensure_little_coder_model_profile).
LC_MODEL_PROFILE = {
    "max_tokens": OUTPUT_BUDGET,  # informational; the wire cap is models.json maxTokens
    "thinking_budget": 1000000,   # never trips the thinking-budget abort (server-bound instead)
    "skill_token_budget": 300,    # unchanged package defaults from here down
    "knowledge_token_budget": 200,
    "system_prompt_budget": 0,
    "max_retries": 1,
    # no `temperature`: the benchmark-profiles extension then injects nothing and
    # SGLang applies the checkpoint's generation_config (T=1.0/top_p .95/top_k 20,
    # the thinking-mode sampling Qwen recommends) -- the same as every other lane.
}


def _little_coder_settings_path() -> Path | None:
    exe = shutil.which("little-coder", path=_base_env(None)["PATH"])  # same PATH the agent runs under
    if not exe:
        return None
    pkg = Path(exe).resolve().parent.parent  # bin/little-coder.mjs -> package root
    path = pkg / ".pi" / "settings.json"
    return path if path.exists() else None


def _ensure_little_coder_model_profile(served: str) -> None:
    """Pin the served model's little-coder profile in the *package* settings.

    little-coder's benchmark-profiles extension resolves per-model profiles from
    the package's own `.pi/settings.json` first and only consults
    ~/.pi/agent/settings.json when that file has no `little_coder` key (it always
    does), so there is no harness-owned override path. An unknown model gets
    `default_model_profile`: `thinking_budget: 4096` -- the thinking-budget
    extension aborts any turn whose reasoning exceeds ~4096 tokens, forces
    thinking "off" (which for Qwen3.8 only drops the `reasoning_effort` field;
    the template still thinks at xhigh) and nudges "commit to an implementation
    now" -- plus `temperature: 0.3` injected on every request. Neither is
    compatible with "max thinking" (at xhigh Qwen3.8 routinely reasons past
    4K tokens; 21/258 and 28/287 sessions breached even at medium). The profile
    wins over LITTLE_CODER_THINKING_BUDGET (profile || env || 4096), so the only
    lever is a `model_profiles["llamacpp/<served>"]` entry.

    Idempotent: rewrites the file only when the entry differs. It lives inside
    the npm package, so an upgrade drops it -- which is why the harness
    re-asserts it on every profile write rather than treating it as one-off
    host setup. Lanes before 2026-09-13 ran with the 4096 budget / T=0.3 defaults.
    """
    path = _little_coder_settings_path()
    if path is None:
        raise RuntimeError("little-coder package .pi/settings.json not found; cannot pin the model profile")
    data = json.loads(path.read_text())
    profiles = data.setdefault("little_coder", {}).setdefault("model_profiles", {})
    key = f"llamacpp/{served}"
    if profiles.get(key) == LC_MODEL_PROFILE:
        return
    profiles[key] = dict(LC_MODEL_PROFILE)
    path.write_text(json.dumps(data, indent=2) + "\n")


def run_little_coder(served: str, repo_dir: Path, prompt: str, timeout: int, log_path: Path,
                     extra_env: dict[str, str] | None = None,
                     server_url: str = "http://127.0.0.1:23334",
                     rtk: bool = False) -> tuple[int, str, str]:
    # little-coder wraps pi-ai; the packaged `llamacpp` provider baseUrl is overridden
    # by LLAMACPP_BASE_URL (config.ts LEGACY_BASE_URL_ENV). model id `llamacpp/<served>`
    # is registered by the harness profile (see _ensure_little_coder_profile) so pi
    # uses the real context window instead of its 32K fallback clone.
    # --print (-p) is REQUIRED: without it pi runs interactively and just *describes* the fix
    # ("I cannot modify files in this environment") instead of using its edit/write tools.
    profile = _ensure_little_coder_profile(served, server_url)
    # --thinking xhigh: pi's default level is "medium" (pi-coding-agent
    # defaults.js), which the Qwen3.8 template honours as a real downgrade
    # (no "think carefully" preamble). The profile's thinkingLevelMap makes
    # xhigh a supported level so it reaches the wire unclamped.
    cmd = ["little-coder", "--print", "--model", f"llamacpp/{served}", "--thinking", "xhigh"]
    scaffold_env = {
        "LLAMACPP_BASE_URL": f"{server_url.rstrip('/')}/v1",
        "LLAMACPP_API_KEY": os.environ.get("SGLANG_API_KEY", "noop"),  # same value as models.json apiKey
        "LITTLE_CODER_MODELS_FILE": str(profile),
        # the /props + /v1/models n_ctx probe can never succeed against SGLang;
        # skipping it removes two HTTP round-trips per instance and a variable.
        "LITTLE_CODER_NO_CTX_PROBE": "1",
    }
    if rtk:
        # little-coder-rtk lane: load the rtk Pi extension so bash tool calls are
        # rewritten to `rtk <cmd>` (compressed output; rtk gain tracks savings).
        # Fail-open by design: extension disables itself if rtk is missing/old.
        cmd[1:1] = ["--extension", str(_ensure_rtk_extension())]
        if not DOCKER:  # rtk binary lives here (the container PATH already has it)
            scaffold_env["PATH"] = f"{Path.home()}/.local/bin:" + _base_env(extra_env)["PATH"]
    return _launch(cmd, str(repo_dir), "little-coder-rtk" if rtk else "little-coder",
                   scaffold_env, extra_env, timeout, log_path, prompt=prompt)


def run_claw(served: str, claw_bin: str, repo_dir: Path, prompt: str, timeout: int, log_path: Path,
             extra_env: dict[str, str] | None = None,
             server_url: str = "http://127.0.0.1:23334") -> tuple[int, str, str]:
    # claw natively speaks OpenAI-compat via OPENAI_BASE_URL/OPENAI_API_KEY; the openai/
    # model-id prefix wins over claw's ambient credential sniffer (USAGE.md provider matrix).
    cmd = [claw_bin, "--model", f"openai/{served}", "--output-format", "text", "prompt", prompt]
    env = _base_env(extra_env, {
        "OPENAI_BASE_URL": f"{server_url.rstrip('/')}/v1",
        "OPENAI_API_KEY": "noop",
    })
    return _popen_agent(cmd, str(repo_dir), env, timeout, log_path)


def _ensure_omp_profile(served: str, server_url: str) -> None:
    """Write the harness-owned omp profile (oh-my-pi). omp validates the model
    against its registry before sending, so the local SGLang endpoint is
    declared as a custom `sglang` provider with one model id = the served
    name. Kept out of ~/.omp so the user's own omp config is untouched.
    Verified 2026-08-30 with omp/18.0.11 (headless -p + --yolo); re-verified 2026-10-22 with
    omp/18.12.2 (wire capture: one streaming chat completion per turn, no title request).

    config.yml: `title.refreshOnReplan: false` closes the title fork (3090 note 2026-10-18 —
    omp's default `title.generator: fork` + `refreshOnReplan: true` re-prefills the WHOLE
    session on the served model whenever the `todo` tool initialises a plan, headless included;
    `--no-title` on the command line is the primary gate, this is belt and braces), and
    `startup.checkUpdate: false` keeps the binary from probing for updates."""
    agent_dir = Path.home() / OMP_PROFILE_DIR / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "config.yml").write_text("startup:\n  checkUpdate: false\ntitle:\n  refreshOnReplan: false\n")
    (agent_dir / "models.yml").write_text(f"""providers:
  sglang:
    name: SGLang local
    api: openai-completions
    baseUrl: {server_url.rstrip('/')}/v1
    apiKey: noop
    models:
      - id: {served}
        name: {served} (SGLang local)
        api: openai-completions
        reasoning: true
        input: [text]
        cost:
          input: 0
          output: 0
          cacheRead: 0
          cacheWrite: 0
        contextWindow: 262144
        maxTokens: {OUTPUT_BUDGET}
""")


OMP_THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")


def _omp_thinking() -> str | None:
    """SWE_OMP_THINKING=<level> passes `--thinking=<level>` to omp, for an experiment cell. Unset, as in
    every published lane, the flag is not passed. omp 18.12.2 names no reasoning effort at any level
    (wire capture): only `off` changes the request, to a top-level `enable_thinking: false`. SGLang reads
    that field from patch 168 on; before it the request kept thinking (check a boot with a probe request
    and count reasoning tokens before a cell). Rows of such a cell carry `omp_thinking`."""
    level = os.environ.get("SWE_OMP_THINKING", "").strip()
    if not level:
        return None
    if level not in OMP_THINKING_LEVELS:
        raise SystemExit(f"SWE_OMP_THINKING={level!r}: expected one of {', '.join(OMP_THINKING_LEVELS)}")
    return level


def run_omp(served: str, repo_dir: Path, prompt: str, timeout: int, log_path: Path,
            extra_env: dict[str, str] | None = None,
            server_url: str = "http://127.0.0.1:23334") -> tuple[int, str, str]:
    # oh-my-pi headless: -p processes the prompt and exits; --yolo auto-approves
    # tool calls (edits/bash) which headless runs need; --no-title disables title
    # generation, whose default `fork` generator replays the whole session to the served
    # model on every `todo` plan init (a hidden second prefill per step — the v5 omp cell
    # before 2026-10-22 ran without it). Model routing via the harness-owned profile
    # written by _ensure_omp_profile; the binary is the pinned OMP_BIN (preflight _check_omp).
    _ensure_omp_profile(served, server_url)
    level = _omp_thinking()
    cmd = [str(OMP_BIN), "--model", f"sglang/{served}", "--yolo", "--no-title",
           *([f"--thinking={level}"] if level else []), "-p"]
    return _launch(cmd, str(repo_dir), "omp", {"PI_CONFIG_DIR": OMP_PROFILE_DIR}, extra_env,
                   timeout, log_path, prompt=prompt)


def _ensure_prime_profile(served: str, server_url: str) -> None:
    """prime-agent reads custom providers from ~/.prime/agent/models.json (the
    user-level file is written idempotently; the Rust build reads the same
    schema and exposes PRIME_AGENT_CODING_AGENT_DIR, which the launcher pins to
    ~/.prime/agent). compat flags follow the doc's SGLang guidance. Verified
    2026-08-30 with prime-agent 0.8.1 (headless -p auto-runs tools) and
    2026-10-19 with the Rust 0.10.0 build against a capturing mock: one
    /v1/chat/completions stream per turn, model=<served>, max_completion_tokens
    = maxTokens, no reasoning_effort / temperature, a single `ipython` tool."""
    d = Path.home() / ".prime" / "agent"
    d.mkdir(parents=True, exist_ok=True)
    (d / "models.json").write_text(json.dumps({
        "providers": {"sglang": {
            "name": "SGLang local",
            "baseUrl": f"{server_url.rstrip('/')}/v1",
            "api": "openai-completions",
            "apiKey": "noop",
            "compat": {"supportsDeveloperRole": False,
                       "supportsReasoningEffort": False},
            # explicit window/output cap (model-registry.js defaults are
            # 128000/16384 when omitted); matches the omp profile so the two
            # pi-derived lanes budget context identically.
            "models": [{"id": served, "contextWindow": 262144, "maxTokens": OUTPUT_BUDGET}],
        }}}, indent=2))


def run_prime(served: str, repo_dir: Path, prompt: str, timeout: int, log_path: Path,
              extra_env: dict[str, str] | None = None,
              server_url: str = "http://127.0.0.1:23334") -> tuple[int, str, str]:
    _ensure_prime_profile(served, server_url)
    # --offline: skip the startup network operations (catalog/update probes) that
    # cannot succeed in the network-less container; the model path is unaffected.
    cmd = [str(PRIME_AGENT_BIN), "--model", f"sglang/{served}", "-p", "--offline"]
    # DO_NOT_TRACK: prime sends pseudonymous usage metrics by default; eval
    # rollouts should not phone home.
    return _launch(cmd, str(repo_dir), "prime", {"DO_NOT_TRACK": "1"}, extra_env, timeout, log_path,
                   prompt=prompt)


def run_dcode(served: str, repo_dir: Path, prompt: str, timeout: int, log_path: Path,
              extra_env: dict[str, str] | None = None,
              server_url: str = "http://127.0.0.1:23334",
              model_id: str | None = None) -> tuple[int, str, str]:
    # deepagents-code headless: -n runs a single task and exits (-q for clean
    # output); tools auto-run in headless mode. Model routing is plain
    # LangChain/openai-SDK env: OPENAI_BASE_URL + `openai:<id>`. The id goes to
    # /v1/responses (deepagents' openai profile), which SGLang >= v0.5.20 checks
    # against its served_model_name -- main() resolves it from /v1/models
    # (_check_responses_api) and passes it as model_id; `served` is the fallback.
    # Inner --timeout stays under the outer SIGKILL window so dcode
    # exits 124 on its own. Verified 2026-08-30 with deepagents-code 0.1.65.
    # --profile-override: deepagents has no profile for `openai:<served>`, and
    # without `max_input_tokens` its summarization middleware falls back to a
    # fixed 170000-token trigger (keep last 6 messages) regardless of the served
    # window. Declaring the window switches it to the profile path (trigger at
    # 85% = ~222.8K, keep 10%) -- verified 2026-09-13 via
    # compute_summarization_defaults() with and without the override (3090 rig
    # found the flag, CROSS-TEAM 2026-09-12). No sampling/effort is sent either
    # way (temperature/reasoning None on the model object).
    # No -n: a piped stdin becomes the headless message (apply_stdin_pipe), which is
    # what -q/--max-turns/--timeout require.
    # --model-params max_tokens: langchain-openai renames it to `max_output_tokens` on
    # the Responses path, so every dcode turn carries the same OUTPUT_BUDGET as the six
    # chat-completions scaffolds. Without it deepagents sends no cap at all and SGLang
    # budgets each turn to the remaining context (~230K): the qwen38 v5 dcode cell of
    # 2026-10-25/26 walled 34/68 (the other six lanes 10-18 on the same ids) with single
    # 86.6K / 80.7K / 38.6K / 36.5K-token thinks that no other lane could have produced
    # (FP8_BAKEOFF_SETUP.md -> Scaffold context budgets). The lane preflight proves the
    # server enforces the field (_check_responses_api).
    cmd = [str(Path.home() / ".local/bin/dcode"),
           "-M", f"openai:{model_id or served}", "-q",
           "--max-turns", "60", "-S", "all", "--allow-fs-tools", "all",
           "--profile-override", json.dumps({"max_input_tokens": 262144}),
           "--model-params", json.dumps({"max_tokens": OUTPUT_BUDGET}),
           "--timeout", str(max(60, timeout - 60))]
    return _launch(cmd, str(repo_dir), "dcode", {
        "OPENAI_BASE_URL": f"{server_url.rstrip('/')}/v1",
        "OPENAI_API_KEY": "noop",
    }, extra_env, timeout, log_path, prompt=prompt)


def capture_diff(repo_dir: Path, start: str = "HEAD") -> tuple[str, dict]:
    """Everything the session changed (modified, untracked, deleted) as a diff against `start`, the
    commit the session began on, and what was left out of it ({"binary": [...], "undecodable": [...]}).

    Against HEAD, a session that commits its own work leaves an empty patch. Binary files and hunks
    that are not UTF-8 (Sphinx's objects.inv: ASCII header + zlib stream, which git prints as a raw
    byte hunk; with text=True that raised UnicodeDecodeError and lost the whole patch,
    sphinx-doc__sphinx-10325, little-coder 2026-09-10) are dropped by patch_clean.clean_capture: left in,
    either costs the row its source hunks in the scorer."""
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    res = subprocess.run(
        ["git", "diff", "--cached", start], cwd=repo_dir, capture_output=True, check=True
    )
    return clean_capture(res.stdout)


def _head(repo_dir: Path) -> str:
    """The commit a session starts on (after _commit_harness_prep), "HEAD" if git cannot say."""
    res = subprocess.run(["git", "rev-parse", "--verify", "-q", "HEAD"], cwd=repo_dir,
                         capture_output=True, text=True)
    return res.stdout.strip() or "HEAD"


def _read_capture_env(path: Path) -> dict:
    """docker_sandbox.sh's capture.env (base / head / stashes) as the prediction row's capture notes."""
    try:
        kv = dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)
    except OSError:
        return {}
    notes = {}
    if kv.get("base") not in (None, "HEAD") and kv.get("head") and kv["head"] != kv["base"]:
        notes["head_moved"] = True
    if kv.get("stashes", "0").isdigit() and int(kv["stashes"]):
        notes["stash_left"] = int(kv["stashes"])
    return notes


def _commit_harness_prep(repo_dir: Path) -> None:
    """Fold harness-made edits into HEAD so capture_diff() returns only what the agent did.

    eval_env.install_deps runs SWE-bench's own `pre_install` commands in the work
    tree (e.g. astropy's `sed ... setuptools==68.0.0 ... pyproject.toml`) and
    `pip install -e .` can leave build artefacts. Left in the tree they end up in
    `git diff`, and in the scoring container -- where the same pre_install has
    already been applied -- that hunk fails `git apply` and gets reverse-applied by
    the `patch --batch` fallback right before the harness re-runs `install`.
    Committing them first makes the agent's tree start clean and keeps the patch
    to the model's edits. No-op when the tree is already clean (e.g. --no-venv).
    """
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo_dir,
                           capture_output=True, text=True).stdout.strip()
    if not dirty:
        return
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "-c", "user.name=swebench-harness", "-c", "user.email=harness@localhost",
                    "-c", "commit.gpgsign=false", "commit", "-q", "--no-verify",
                    "-m", "[swebench harness] pre_install env prep (not part of the model patch)"],
                   cwd=repo_dir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


MIN_FREE_BYTES = 2 * 1024 ** 3
EX_TEMPFAIL = 75
EX_SERVER_DEAD = 77  # /health unreachable: run_model_cycle.sh relaunches the server and reruns the lane


def _disk_guard(*paths) -> str | None:
    """Return a message naming the first filesystem under `paths` (plus the temp dir)
    with < MIN_FREE_BYTES free, else None.

    A full host filesystem does not stop a rollout -- it degrades it: scaffolds fail
    to load extensions or write session state, every agent tool call errors, and the
    lane keeps producing empty diffs for days (2026-08-31: RCCL INFO logging filled
    the 31 GB /tmp tmpfs ~8 h into a 7-lane cycle). Fail loudly instead.
    """
    seen: set[int] = set()
    for raw in (tempfile.gettempdir(), *paths):
        p = Path(raw)
        while not p.exists():
            p = p.parent
        try:
            dev = os.stat(p).st_dev
            if dev in seen:
                continue
            seen.add(dev)
            free = shutil.disk_usage(p).free
        except OSError:
            continue
        if free < MIN_FREE_BYTES:
            return f"{p} has only {free / 1024**3:.2f} GiB free (< {MIN_FREE_BYTES / 1024**3:.0f} GiB)"
    return None


def _wait_server_healthy(server_url: str, max_wait: int = 1200, poll: int = 10,
                         dead_after_refused: int = 6) -> bool:
    """Poll <server_url>/health until it responds 200 or max_wait elapses. RDNA4 servers
    HSAIL-crash periodically under load (HSA invalid-packet abort, 2026-10-20 the second
    time); a shard PAUSES here rather than burning a full rollout timeout writing an empty
    diff against a dead server. Returns True if healthy, False if it never recovered — and
    False early once `dead_after_refused` consecutive polls could not even connect (nothing
    listens on the port: the server process is gone, no amount of waiting brings it back;
    a busy server answers 000 by timing out, which does not count as refused)."""
    import urllib.request, urllib.error, time as _t
    deadline = _t.time() + max_wait
    refused = 0
    while _t.time() < deadline:
        try:
            with urllib.request.urlopen(f"{server_url}/health", timeout=5) as r:
                if getattr(r, "status", 200) == 200:
                    return True
            refused = 0
        except urllib.error.URLError as e:
            reason = getattr(e, "reason", None)
            if isinstance(reason, ConnectionRefusedError) or (
                    isinstance(reason, OSError) and getattr(reason, "errno", None) == 111):
                refused += 1
                if refused >= dead_after_refused:
                    return False
            else:
                refused = 0
        except Exception:
            refused = 0
        _t.sleep(poll)
    return False


def main():
    args = parse_args()

    served = args.served_name or args.model.split("/", 1)[-1]
    # Wire audits: SWEBENCH_HOST_SERVER_URL points every host-side request (preflight, health,
    # the bridge's TCP side) at a capture endpoint while the scaffolds keep talking to
    # args.server_url (their profiles and the in-container bridge port are written from it).
    # Lets one docker rollout run against capture_endpoint.py without touching the live server.
    host_url = os.environ.get("SWEBENCH_HOST_SERVER_URL") or args.server_url
    if host_url != args.server_url:
        print(f"WIRE AUDIT: host-side requests go to {host_url}; scaffolds still see {args.server_url}",
              flush=True)
    print(f"Preflight: canary chat completion against {host_url} (model={served})...", flush=True)
    # RETRY: right after a heavy prior cell (or mid-watchdog-restart) the server can be slow to
    # first-token and a single 30s canary times out — that previously fail-fast-exited the shard
    # and produced a 0/0 cell. Poll ~10min for a healthy canary before giving up.
    ok, info = False, "no attempt"
    for attempt in range(12):
        ok, info = preflight_canary(host_url, served)
        if ok:
            break
        print(f"  preflight {attempt+1}/12 failed ({info}) — server warming/restarting, retry 45s", flush=True)
        time.sleep(45)
    if not ok:
        print(f"  PREFLIGHT FAILED after retries: {info} — refusing to start rollout", flush=True)
        sys.exit(2)
    print(f"  preflight {info}", flush=True)
    if args.scaffold in ("opencode", "opencode-dcp"):
        print(f"  preflight {_check_opencode_limits(served, dcp=(args.scaffold == 'opencode-dcp'))}", flush=True)
    dcode_model = served
    if args.scaffold == "dcode":
        dcode_model, info = _check_responses_api(host_url, served)
        print(f"  preflight {info}", flush=True)
    if args.scaffold == "prime":
        print(f"  preflight {_check_prime_agent(args.neutral_cues)}", flush=True)
    if args.scaffold == "omp":
        print(f"  preflight {_check_omp(args.neutral_cues)}", flush=True)

    out = Path(args.out)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    global SANDBOX, DOCKER
    if args.docker:
        import getpass
        for need in (DOCKER_NODE_DIR, DOCKER_RG):
            if not need.exists():
                raise SystemExit(f"  PREFLIGHT FAILED: {need} missing (portable toolchain for the containers)")
        bridge_sock, port = _start_bridge(args.server_url, host_url,
                                          sock_name="bridge" if args.neutral_cues else "swebench-bridge")
        DOCKER = {"bridge_sock": bridge_sock, "port": port, "uid": os.getuid(), "gid": os.getgid(),
                  "user": getpass.getuser(), "out": out, "neutral": args.neutral_cues}
        if args.neutral_cues:
            _apply_neutral_names()
        print(f"Sandbox: docker per instance ({DOCKER_IMAGE_PREFIX}<iid>, no network; "
              f"server via {bridge_sock} -> :{port}; scaffold mounts {DOCKER_MOUNTS[args.scaffold]})", flush=True)
        if args.neutral_cues:
            # Every bind-mount source path is readable from inside the container
            # (/proc/self/mountinfo), so none may name the benchmark (_apply_neutral_names
            # regenerates the profiles under neutral names and switches to the toolchain
            # mirror; this catches anything a later edit adds).
            ro, rw = DOCKER_MOUNTS[args.scaffold]
            sources = ([DOCKER_NODE_DIR, DOCKER_RG] + [Path.home() / r for r in DOCKER_MOUNTS_RO_COMMON + ro + rw]
                       + DOCKER_MOUNTS_ABS_RO.get(args.scaffold, []))
            bad = [str(p) for p in sources if p.exists() and CUE_RE.search(str(p.resolve()))]
            if bad:
                raise SystemExit("  PREFLIGHT FAILED: --neutral-cues, but these mount sources name the "
                                 "benchmark (visible in the container's /proc/self/mountinfo): "
                                 + ", ".join(bad))
            DOCKER_STAGE_ROOT.mkdir(parents=True, exist_ok=True)
            print(f"Cues: neutral (tree at {NEUTRAL_ROOT}repo-<hash>, base commit {NEUTRAL_COMMIT_MSG!r}, "
                  f"staging under {DOCKER_STAGE_ROOT}, toolchain {DOCKER_NODE_DIR.parent})", flush=True)
    elif args.neutral_cues:
        raise SystemExit("  --neutral-cues requires --docker")
    elif args.no_sandbox:
        print("Sandbox: OFF (host network, whole work root visible)", flush=True)
    else:
        bridge_sock, port = _start_bridge(args.server_url, host_url)
        SANDBOX = {"bridge_sock": bridge_sock, "port": port}
        print(f"Sandbox: bwrap per instance (no network; server via {bridge_sock} -> :{port})", flush=True)

    print(f"Loading dataset {args.dataset}/{args.split}...", flush=True)
    ds = load_dataset(args.dataset, args.split)
    print(f"  {len(ds)} instances total", flush=True)

    if args.instance_ids:
        ds = [r for r in ds if r["instance_id"] in args.instance_ids]
        print(f"  filtered to {len(ds)} via --instance-ids", flush=True)
    elif args.instances:
        ds = list(ds)[: args.instances]
        print(f"  truncated to first {len(ds)} via --instances", flush=True)

    shard_sfx = ""
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        ds = [r for idx, r in enumerate(ds) if idx % n == k]
        shard_sfx = f".{k}_{n}"
        print(f"  shard {k}/{n}: {len(ds)} instances", flush=True)

    predictions_path = out / f"predictions{shard_sfx}.jsonl"
    existing = set()
    if args.skip_existing and predictions_path.exists():
        for line in predictions_path.read_text().splitlines():
            try:
                existing.add(json.loads(line)["instance_id"])
            except Exception:
                pass

    empty_streak = 0
    with predictions_path.open("a") as fp:
        for i, row in enumerate(ds):
            iid = row["instance_id"]
            if iid in existing:
                print(f"[{i+1}/{len(ds)}] {iid}  SKIP (exists)", flush=True)
                continue

            print(f"[{i+1}/{len(ds)}] {iid}  repo={row['repo']}  base={row['base_commit'][:8]}", flush=True)
            low = _disk_guard(*((out, "/data/docker", "/data/containerd") if DOCKER
                                else (workdir, args.venvdir, out)))
            if low:
                print(f"\nABORT: {low} -- a full filesystem degrades every following rollout; "
                      f"free space and resume with --skip-existing (no prediction written for {iid}).",
                      flush=True)
                sys.exit(EX_TEMPFAIL)
            t0 = time.time()
            try:
                venv = None
                venv_ok = None  # None: no env attempted; True/False: install result
                image = None
                if DOCKER:
                    # The work tree lives inside the container at DOCKER_WORK_ROOT/<iid>
                    # (docker_sandbox.sh moves the image's /testbed there) -- the path the
                    # bake-off lanes use on the host, so the session stores record an audited
                    # path; nothing is created on the host, --workdir is ignored.
                    inst_dir = Path(container_dir(iid, DOCKER["neutral"]))
                    image = _docker_image(iid)
                    if not _docker_image_present(image):
                        print(f"  DOCKER IMAGE MISSING: {image} -- no rollout (infra; pull it and resume)", flush=True)
                        fp.write(json.dumps({"instance_id": iid, "model_name_or_path": args.model,
                                             "scaffold": args.scaffold, "model_patch": "",
                                             "rollout_returncode": -1,
                                             "rollout_error": f"infra_docker_image_missing: {image}",
                                             "rollout_seconds": 0.0, "docker": True}) + "\n")
                        fp.flush()
                        continue
                    out_dir = out / "docker" / iid
                    shutil.rmtree(out_dir, ignore_errors=True)
                    out_dir.mkdir(parents=True)
                    name = f"swebench-{args.scaffold}-{iid}"
                    _docker_rm(name)  # a stale container from a killed run would block the name
                    stage = None
                    if DOCKER["neutral"]:
                        stage = DOCKER_STAGE_ROOT / neutral_slug(iid)
                        shutil.rmtree(stage, ignore_errors=True)
                        (stage / "out").mkdir(parents=True)
                        here = Path(__file__).resolve().parent
                        for script in ("docker_sandbox.sh", "docker_bridge.py"):
                            _neutral_copy(here / script, stage / script)
                    DOCKER.update(iid=iid, image=image, name=name, out_dir=out_dir, stage=stage,
                                  work_dir=str(inst_dir),
                                  arg_id=neutral_slug(iid) if DOCKER["neutral"] else iid)
                    venv, venv_ok = True, True  # the image's testbed env: the scoring environment
                    print(f"  env: {image} (testbed env; no network)", flush=True)
                else:
                    try:
                        inst_dir = ensure_repo(row["repo"], row["base_commit"], workdir, iid)
                    except subprocess.CalledProcessError as e:
                        print(f"  CLONE FAIL: {e}", flush=True)
                        continue

                # Pre-rollout venv setup so the model can run pytest mid-iteration.
                # If install fails we still attempt the rollout (read-edit-pray fallback),
                # but the prompt warns the model that tests aren't available.
                if not args.no_venv and not DOCKER:
                    from eval_env import make_venv, install_deps, spec_overrides, venv_python
                    from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS
                    spec = MAP_REPO_VERSION_TO_SPECS.get(row["repo"], {}).get(row["version"])
                    if spec:
                        env_log = out / "logs" / f"{iid}.env.log"
                        ov = spec_overrides(row["repo"], row["version"])
                        pyver = venv_python(spec, row["repo"], row["version"])
                        try:
                            v = make_venv(Path(args.venvdir), iid, pyver)
                            if install_deps(v, inst_dir, spec, env_log, overrides=ov):
                                venv = v
                                print(f"  env: venv ready ({pyver}, {len(spec.get('pip_packages', []))} pkgs)", flush=True)
                            else:
                                print(f"  env: install FAILED — falling back to no-venv prompt", flush=True)
                        except subprocess.CalledProcessError as e:
                            print(f"  env: venv setup crashed: {e} — falling back", flush=True)
                        venv_ok = venv is not None

                # Harness edits (pre_install seds, build artefacts) must not reach the patch.
                start_commit = "HEAD"
                if not DOCKER:
                    _commit_harness_prep(inst_dir)
                    start_commit = _head(inst_dir)

                prompt = (PROMPT_TEMPLATE_IMAGE if DOCKER else PROMPT_TEMPLATE if venv
                          else PROMPT_NO_VENV).format(
                    problem_statement=row["problem_statement"],
                    hints=row.get("hints_text", "") or "(none)",
                )
                log_path = out / "logs" / f"{iid}.log"
                extra_env = {}
                if venv and not DOCKER:
                    extra_env = {
                        "VIRTUAL_ENV": str(venv),
                        "PATH": f"{venv}/bin",
                    }
                # RDNA4 HSAIL crashes happen mid-run. Wait for health here instead of burning a
                # 1800s timeout + empty diff. If the server is gone (port refused for a minute)
                # or never recovers (>20min), stop the lane with EX_SERVER_DEAD: the cycle
                # script relaunches the server and reruns this lane with --skip-existing, so
                # the instance is retried. Skipping and moving on (the pre-2026-10-22
                # behaviour) cost 97 instances x 20 min on the v5 prime lane with nobody
                # restarting anything -- the chain has no server watchdog.
                if not _wait_server_healthy(host_url):
                    print(f"  SERVER DEAD — stop lane at {iid} (no prediction; exit {EX_SERVER_DEAD} "
                          f"so the cycle relaunches the server and resumes here)", flush=True)
                    sys.exit(EX_SERVER_DEAD)
                if SANDBOX is not None:
                    SANDBOX.update(inst_dir=inst_dir, venv_dir=venv)
                if args.scaffold in ("opencode", "opencode-dcp"):
                    rc, _stdout, _stderr = run_opencode(args.model, inst_dir, prompt, args.timeout,
                                                        log_path, extra_env=extra_env,
                                                        dcp=(args.scaffold == "opencode-dcp"))
                elif args.scaffold in ("little-coder", "little-coder-rtk"):
                    rc, _stdout, _stderr = run_little_coder(served, inst_dir, prompt, args.timeout,
                                                            log_path, extra_env=extra_env,
                                                            server_url=args.server_url,
                                                            rtk=(args.scaffold == "little-coder-rtk"))
                elif args.scaffold == "omp":
                    rc, _stdout, _stderr = run_omp(served, inst_dir, prompt, args.timeout,
                                                   log_path, extra_env=extra_env,
                                                   server_url=args.server_url)
                elif args.scaffold == "prime":
                    rc, _stdout, _stderr = run_prime(served, inst_dir, prompt, args.timeout,
                                                     log_path, extra_env=extra_env,
                                                     server_url=args.server_url)
                elif args.scaffold == "dcode":
                    rc, _stdout, _stderr = run_dcode(served, inst_dir, prompt, args.timeout,
                                                     log_path, extra_env=extra_env,
                                                     server_url=args.server_url,
                                                     model_id=dcode_model)
                else:  # claw-code
                    rc, _stdout, _stderr = run_claw(served, args.claw_bin, inst_dir, prompt, args.timeout,
                                                    log_path, extra_env=extra_env,
                                                    server_url=args.server_url)
                if DOCKER:
                    # docker_sandbox.sh stripped the scratch dirs and captured the diff in
                    # the container; a missing file means it never reached that step
                    # (prep/bridge failure -> rc 96/97, or the outer timeout killed it).
                    _docker_rm(DOCKER["name"])
                    if DOCKER["stage"] is not None:  # neutral: results back to the canonical out dir
                        for f in (DOCKER["stage"] / "out").iterdir():
                            shutil.copyfile(f, DOCKER["out_dir"] / f.name)
                        shutil.rmtree(DOCKER["stage"], ignore_errors=True)
                    diff_path = DOCKER["out_dir"] / "model.diff"
                    if diff_path.exists():
                        diff, capture = clean_capture(diff_path.read_bytes())
                        capture.update(_read_capture_env(DOCKER["out_dir"] / "capture.env"))
                    else:
                        diff, capture = "", {}
                        print(f"  docker: no /out/model.diff from the container (rc={rc})", flush=True)
                else:
                    # strip agent scratch dirs so they don't pollute the captured diff
                    subprocess.run(["rm", "-rf",
                                    str(inst_dir / ".claw"), str(inst_dir / ".opencode"),
                                    str(inst_dir / ".cache"), str(inst_dir / ".pi"),
                                    str(inst_dir / ".omp"), str(inst_dir / ".prime"),
                                    str(inst_dir / ".deepagents")], check=False)
                    diff, capture = capture_diff(inst_dir, start_commit)
                (out / "predictions" / f"{iid}.diff").write_text(diff)

                entry = {
                    "instance_id": iid,
                    "model_name_or_path": args.model,
                    "scaffold": args.scaffold,
                    "model_patch": diff,
                    "rollout_returncode": rc,
                    "rollout_seconds": round(time.time() - t0, 1),
                    # audit_predictions.py re-rolls venv=False as infra_no_venv
                    "venv": venv_ok,
                    "sandbox": SANDBOX is not None or DOCKER is not None,
                    "docker": DOCKER is not None,
                    "work_dir": str(inst_dir),
                }
                if DOCKER:
                    entry["image"] = image
                    entry["neutral_cues"] = DOCKER["neutral"]
                if capture:
                    # binary / undecodable: files dropped from the patch; head_moved: the session
                    # committed; stash_left: work in a stash at exit, saved to docker/<iid>/stash.diff
                    entry["capture"] = capture
                    print(f"  capture: {json.dumps(capture)[:300]}", flush=True)
                if SCAFFOLD_PIN:
                    entry["scaffold_pin"] = SCAFFOLD_PIN  # e.g. omp@18.12.2 (3090 row field of the same name)
                if args.scaffold == "omp" and _omp_thinking():
                    entry["omp_thinking"] = _omp_thinking()
                fp.write(json.dumps(entry) + "\n")
                fp.flush()

                non_empty = "yes" if diff.strip() else "EMPTY"
                print(f"  done rc={rc} elapsed={entry['rollout_seconds']}s diff={non_empty} ({len(diff)}B)", flush=True)

                if diff.strip():
                    empty_streak = 0
                else:
                    empty_streak += 1
                    if empty_streak >= args.max_empty_streak:
                        print(f"\nABORT: {empty_streak} consecutive empty diffs — likely a server/template/permissions regression. "
                              f"Re-run preflight before resuming.", flush=True)
                        sys.exit(3)
            except Exception as e:
                # Per-instance safety net: log and skip so one bad task can't kill 300.
                import traceback
                print(f"  SKIP (instance crashed): {type(e).__name__}: {e}", flush=True)
                traceback.print_exc()
                fp.write(json.dumps({"instance_id": iid, "model_name_or_path": args.model,
                                     "model_patch": "", "rollout_returncode": -1,
                                     "rollout_error": f"{type(e).__name__}: {e}",
                                     "rollout_seconds": round(time.time() - t0, 1)}) + "\n")
                fp.flush()
                continue


if __name__ == "__main__":
    sys.exit(main())
