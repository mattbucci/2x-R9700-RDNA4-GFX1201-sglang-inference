#!/usr/bin/env python3
"""Run swebench.harness.run_evaluation with extra settings on the eval containers.

The harness builds its containers with fixed arguments. This wrapper patches docker-py in the harness process (the
harness creates containers from threads of that process) and then runs the harness unchanged:

  SWE_EVAL_EXTRA_HOSTS  JSON object of host name to address, added to every eval container (extra_hosts)
  SWE_EVAL_CA_FILE      PEM file appended, after a container starts, to the CA bundles the testbed's own `requests`
                        verifies with (requests/cacert.pem and requests.certs.where())
  SWE_EVAL_CPUS         JSON object of instance id to a CPU count (0.5 is half a core), set as the CPU quota of that
                        instance's eval container

score_docker.py uses it to put a local httpbin behind the name httpbin.org (local_httpbin.py) and to slow the
instances whose tests depend on the host's speed. Only containers named sweb.eval.* are touched. With no variable
set it is the stock harness.
"""
import io, json, os, runpy, sys, tarfile

import docker.models.containers as dmc

HOSTS = json.loads(os.environ.get("SWE_EVAL_EXTRA_HOSTS") or "{}")
CA = os.environ.get("SWE_EVAL_CA_FILE") or ""
CPUS = {str(k).lower(): float(v) for k, v in json.loads(os.environ.get("SWE_EVAL_CPUS") or "{}").items()}
_create, _start = dmc.ContainerCollection.create, dmc.Container.start

APPEND = r'''
source /opt/miniconda3/bin/activate testbed 2>/dev/null
cd /testbed 2>/dev/null
python - <<'PY'
import os
paths = set()
try:
    import requests
    p = os.path.join(os.path.dirname(requests.__file__), "cacert.pem")
    if os.path.exists(p): paths.add(p)
    try:
        import requests.certs as c
        w = c.where()
        if w and os.path.isfile(w): paths.add(w)
    except Exception as e:
        print("no requests.certs:", e)
except Exception as e:
    print("no requests in the testbed:", e)
ca = open("/httpbin-ca.pem").read()
for p in sorted(paths):
    with open(p, "a") as f: f.write("\n" + ca)
    print("local CA appended to", p)
if not paths: print("no CA bundle found")
PY
'''


def cpu_limit(name):
    """CPUs for the eval container of a limited instance (the harness names it sweb.eval.<instance id>.<run id>)."""
    for iid, cpus in CPUS.items():
        if str(name).startswith(f"sweb.eval.{iid}.") and cpus > 0:
            return cpus
    return None


def create(self, image, command=None, **kw):
    name = str(kw.get("name", ""))
    if HOSTS and name.startswith("sweb.eval."):
        kw["extra_hosts"] = {**(kw.get("extra_hosts") or {}), **HOSTS}
    cpus = cpu_limit(name)
    if cpus:
        kw["nano_cpus"] = int(cpus * 1e9)
        print(f"[eval_container_shim] {name}: limited to {cpus} CPU", flush=True)
    return _create(self, image, command, **kw)


def start(self, **kw):
    r = _start(self, **kw)
    if CA and str(self.name).startswith("sweb.eval."):
        data = open(CA, "rb").read()
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as t:
            ti = tarfile.TarInfo("httpbin-ca.pem")
            ti.size, ti.mode = len(data), 0o644
            t.addfile(ti, io.BytesIO(data))
        self.put_archive("/", buf.getvalue())
        rc, out = self.exec_run(["/bin/bash", "-c", APPEND], user="root")
        print(f"[eval_container_shim] {self.name}: rc={rc} {out.decode(errors='replace').strip()[:300]}", flush=True)
    return r


dmc.ContainerCollection.create, dmc.Container.start = create, start

if __name__ == "__main__":
    print(f"[eval_container_shim] hosts={HOSTS} ca={CA} cpus={CPUS}", flush=True)
    sys.argv = ["run_evaluation"] + sys.argv[1:]
    runpy.run_module("swebench.harness.run_evaluation", run_name="__main__")
