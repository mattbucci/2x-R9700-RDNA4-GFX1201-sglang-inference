#!/usr/bin/env python3
"""A local httpbin behind the name httpbin.org for scoring the psf/requests instances (issue 74).

The requests test suites of SWE-bench Lite call httpbin.org, over plain HTTP through `HTTPBIN_URL`'s default and over
hard-coded https:// URLs. On 2026-12-16 the dataset's own patch failed five of the six instances on this rig for
that reason alone: the eval image's 2014 CA bundle no longer verifies httpbin.org's certificate, httpbin.org answers
429 under load, and its redirects no longer behave as the tests expect. With this server in place of the public one
the six gold patches resolve, twice out of twice.

score_docker.py calls start() when a prediction names a psf__requests instance, runs the harness through
eval_container_shim.py with the returned environment, and calls stop(). The key pair is generated per host under the
scorer's temp directory and mounted into the httpbin container; nothing secret is kept in the repository.
"""
import json, os, subprocess, time
from pathlib import Path

PREFIX = "psf__requests-"
IMAGE = "swe-local-httpbin:0.10.4"
BASE_IMAGE = "sweb.eval.x86_64.psf__requests-3362:latest"
HERE = Path(__file__).resolve().parent
DOCKER = os.environ.get("DOCKER_BIN", "docker").split()

SMOKE = (
    "import ssl, urllib.request\n"
    "print('http', urllib.request.urlopen('http://127.0.0.1/get', timeout=10).status)\n"
    "ctx = ssl.create_default_context(cafile='/certs/ca.pem')\n"
    "print('https', urllib.request.urlopen('https://localhost/status/200', timeout=10, context=ctx).status)\n"
)


def needed(instance_ids) -> bool:
    return any(str(i).startswith(PREFIX) for i in instance_ids)


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def ensure_certs(certdir) -> Path:
    """A local CA and a server certificate for httpbin.org, made once per host. Returns the CA file."""
    d = Path(certdir)
    d.mkdir(parents=True, exist_ok=True)
    ca, key = d / "ca.pem", d / "ca.key"
    if not (ca.exists() and (d / "server.pem").exists() and (d / "server.key").exists()):
        ext = d / "san.ext"
        ext.write_text("subjectAltName=DNS:httpbin.org,DNS:www.httpbin.org,DNS:localhost,IP:127.0.0.1\n"
                       "basicConstraints=CA:FALSE\nkeyUsage=digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\n")
        steps = [
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(ca),
             "-days", "3650", "-subj", "/CN=swe-eval local httpbin CA", "-sha256"],
            ["openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(d / "server.key"),
             "-out", str(d / "server.csr"), "-subj", "/CN=httpbin.org"],
            ["openssl", "x509", "-req", "-in", str(d / "server.csr"), "-CA", str(ca), "-CAkey", str(key),
             "-CAcreateserial", "-out", str(d / "server.pem"), "-days", "3650", "-sha256", "-extfile", str(ext)],
        ]
        for s in steps:
            r = _run(s)
            if r.returncode != 0:
                raise RuntimeError(f"openssl failed: {' '.join(s[:3])}: {r.stderr.strip()[-200:]}")
        for f in (key, d / "server.key"):
            f.chmod(0o600)
        (d / "server.pem").chmod(0o644)
    return ca


def container_name(run_id: str) -> str:
    return "swe-httpbin-" + "".join(c if c.isalnum() or c in "-_." else "-" for c in run_id)[:80]


def start(run_id: str, certdir) -> dict:
    """Start the server. Returns {"name", "ip", "env"}; raises RuntimeError when it cannot serve."""
    ca = ensure_certs(certdir)
    if _run(DOCKER + ["image", "inspect", IMAGE]).returncode != 0:
        if _run(DOCKER + ["image", "inspect", BASE_IMAGE]).returncode != 0:
            raise RuntimeError(f"base image {BASE_IMAGE} is not on this host yet (score that instance once)")
        b = _run(DOCKER + ["build", "-q", "-t", IMAGE, str(HERE / "httpbin")])
        if b.returncode != 0:
            raise RuntimeError(f"image build failed: {b.stderr.strip()[-300:]}")
    name = container_name(run_id)
    _run(DOCKER + ["rm", "-f", name])
    # The server key is 0600 on the host; the container runs as root and reads it through the mount.
    r = _run(DOCKER + ["run", "-d", "--name", name, "-v", f"{Path(certdir).resolve()}:/certs:ro", IMAGE])
    if r.returncode != 0:
        raise RuntimeError(f"container start failed: {r.stderr.strip()[-300:]}")
    out = ""
    for _ in range(15):
        time.sleep(2)
        s = _run(DOCKER + ["exec", name, "/opt/miniconda3/bin/python", "-c", SMOKE])
        out = (s.stdout + s.stderr).strip()
        if "http 200" in s.stdout and "https 200" in s.stdout:
            break
    else:
        stop(name)
        raise RuntimeError(f"server did not answer on 80 and 443: {out[-300:]}")
    ip = _run(DOCKER + ["inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", name]).stdout.strip()
    if not ip:
        stop(name)
        raise RuntimeError("container has no address on the bridge network")
    env = {"SWE_EVAL_EXTRA_HOSTS": json.dumps({"httpbin.org": ip, "www.httpbin.org": ip}), "SWE_EVAL_CA_FILE": str(ca)}
    return {"name": name, "ip": ip, "env": env}


def stop(name: str) -> None:
    _run(DOCKER + ["rm", "-f", name])
