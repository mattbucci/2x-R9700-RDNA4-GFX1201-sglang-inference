#!/usr/bin/env python3
"""Local httpbin for the psf/requests instances and the eval-container shim (issue 74). No Docker daemon is used.

Run with the harness interpreter, which has docker-py (the shim test is skipped without it):
  cd evals/swebench && /data/swebench-harness-env/bin/python -m unittest test_local_httpbin.py
"""
import importlib.util, io, json, os, shutil, subprocess, tarfile, tempfile, types, unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE))
import local_httpbin  # noqa: E402
import gold_check  # noqa: E402

try:
    import docker.models.containers as dmc
except ImportError:  # pragma: no cover
    dmc = None


class Needed(unittest.TestCase):
    def test_only_requests_instances_need_the_server(self):
        self.assertTrue(local_httpbin.needed(["django__django-11099", "psf__requests-2317"]))
        self.assertFalse(local_httpbin.needed(["django__django-11099", "sympy__sympy-20590"]))
        self.assertFalse(local_httpbin.needed([]))

    def test_container_name_is_a_docker_name(self):
        n = local_httpbin.container_name("qwen4-omp v5/mtp:hard")
        self.assertTrue(n.startswith("swe-httpbin-"))
        self.assertRegex(n, r"^[A-Za-z0-9][A-Za-z0-9_.-]+$")


@unittest.skipUnless(shutil.which("openssl"), "openssl is not installed")
class Certs(unittest.TestCase):
    def test_server_certificate_chains_to_the_local_ca_and_names_httpbin(self):
        with tempfile.TemporaryDirectory() as d:
            ca = local_httpbin.ensure_certs(d)
            self.assertEqual(ca, Path(d) / "ca.pem")
            v = subprocess.run(["openssl", "verify", "-CAfile", str(ca), str(Path(d) / "server.pem")], capture_output=True, text=True)
            self.assertEqual(v.returncode, 0, v.stderr)
            t = subprocess.run(["openssl", "x509", "-in", str(Path(d) / "server.pem"), "-noout", "-text"], capture_output=True, text=True).stdout
            self.assertIn("DNS:httpbin.org", t)
            self.assertEqual(oct((Path(d) / "server.key").stat().st_mode & 0o777), "0o600")
            before = ca.read_bytes()
            self.assertEqual(local_httpbin.ensure_certs(d).read_bytes(), before)   # made once per host


class Start(unittest.TestCase):
    def test_missing_base_image_raises_instead_of_serving_nothing(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(local_httpbin, "ensure_certs", return_value=Path(d) / "ca.pem"), \
                mock.patch.object(local_httpbin, "_run", return_value=types.SimpleNamespace(returncode=1, stdout="", stderr="no such image")):
            with self.assertRaises(RuntimeError) as e:
                local_httpbin.start("cell", d)
            self.assertIn("base image", str(e.exception))

    def test_start_returns_the_shim_environment(self):
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            out = ""
            if "exec" in cmd:
                out = "http 200\nhttps 200\n"
            if "inspect" in cmd and "-f" in cmd:
                out = "172.17.0.7\n"
            return types.SimpleNamespace(returncode=0, stdout=out, stderr="")

        with tempfile.TemporaryDirectory() as d, mock.patch.object(local_httpbin, "ensure_certs", return_value=Path(d) / "ca.pem"), \
                mock.patch.object(local_httpbin, "_run", side_effect=run), mock.patch.object(local_httpbin.time, "sleep"):
            h = local_httpbin.start("cell", d)
        self.assertEqual(h["ip"], "172.17.0.7")
        self.assertEqual(json.loads(h["env"]["SWE_EVAL_EXTRA_HOSTS"]), {"httpbin.org": "172.17.0.7", "www.httpbin.org": "172.17.0.7"})
        self.assertTrue(h["env"]["SWE_EVAL_CA_FILE"].endswith("ca.pem"))
        self.assertTrue(any("run" in c and "-v" in c for c in calls))   # the certificates are mounted, not baked in
        self.assertFalse(any("build" in c for c in calls))              # the image exists: no rebuild


@unittest.skipUnless(dmc, "docker-py is not installed (use the harness interpreter)")
class Shim(unittest.TestCase):
    def test_only_eval_containers_get_the_host_alias_and_the_ca(self):
        calls = []
        orig = dmc.ContainerCollection.create, dmc.Container.start
        dmc.ContainerCollection.create = lambda self, image, command=None, **kw: calls.append(("create", kw)) or "C"
        dmc.Container.start = lambda self, **kw: calls.append(("start", self.name)) or None
        with tempfile.NamedTemporaryFile("w", suffix=".pem") as ca:
            ca.write("-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n")
            ca.flush()
            env = {"SWE_EVAL_EXTRA_HOSTS": '{"httpbin.org": "172.17.0.9"}', "SWE_EVAL_CA_FILE": ca.name}
            try:
                with mock.patch.dict(os.environ, env):
                    spec = importlib.util.spec_from_file_location("eval_container_shim_under_test", HERE / "eval_container_shim.py")
                    m = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(m)

                class Api:
                    def put_archive(self, cid, path, data):
                        calls.append(("put", path, tarfile.open(fileobj=io.BytesIO(data)).getnames()))
                        return True
                    def exec_create(self, *a, **k):
                        calls.append(("exec", k.get("user")))
                        return {"Id": "x"}
                    def exec_start(self, *a, **k):
                        return b"local CA appended to /testbed/requests/cacert.pem\n"
                    def exec_inspect(self, *a, **k):
                        return {"ExitCode": 0}

                client = types.SimpleNamespace(api=Api())
                cc = dmc.ContainerCollection(client=client)
                cc.create("sweb.eval.x86_64.psf__requests-1963:latest", name="sweb.eval.psf__requests-1963.cell", user="root")
                cc.create("swe-local-httpbin:0.10.4", name="swe-httpbin-cell")
                dmc.Container(attrs={"Id": "a", "Name": "/sweb.eval.psf__requests-1963.cell"}, client=client, collection=cc).start()
                dmc.Container(attrs={"Id": "b", "Name": "/swe-httpbin-cell"}, client=client, collection=cc).start()
            finally:
                dmc.ContainerCollection.create, dmc.Container.start = orig
        creates = [c[1] for c in calls if c[0] == "create"]
        self.assertEqual(creates[0]["extra_hosts"], {"httpbin.org": "172.17.0.9"})
        self.assertNotIn("extra_hosts", creates[1])
        self.assertEqual([c for c in calls if c[0] == "put"], [("put", "/", ["httpbin-ca.pem"])])
        self.assertEqual([c for c in calls if c[0] == "exec"], [("exec", "root")])


@unittest.skipUnless(dmc, "docker-py is not installed (use the harness interpreter)")
class CpuLimit(unittest.TestCase):
    def test_only_the_named_instance_gets_a_quota(self):
        calls = []
        orig = dmc.ContainerCollection.create, dmc.Container.start
        dmc.ContainerCollection.create = lambda self, image, command=None, **kw: calls.append(kw) or "C"
        try:
            with mock.patch.dict(os.environ, {"SWE_EVAL_CPUS": '{"matplotlib__matplotlib-23913": 0.5, "x__y-1": 0}'}):
                os.environ.pop("SWE_EVAL_EXTRA_HOSTS", None), os.environ.pop("SWE_EVAL_CA_FILE", None)
                spec = importlib.util.spec_from_file_location("eval_container_shim_cpu_test", HERE / "eval_container_shim.py")
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
            cc = dmc.ContainerCollection(client=types.SimpleNamespace(api=None))
            cc.create("img", name="sweb.eval.matplotlib__matplotlib-23913.cell")
            cc.create("img", name="sweb.eval.matplotlib__matplotlib-239130.cell")   # another instance, same prefix
            cc.create("img", name="sweb.eval.x__y-1.cell")                          # 0 is no limit
            cc.create("img", name="swe-httpbin-cell")
        finally:
            dmc.ContainerCollection.create, dmc.Container.start = orig
        self.assertEqual([c.get("nano_cpus") for c in calls], [500_000_000, None, None, None])
        self.assertTrue(all("extra_hosts" not in c for c in calls))

    def test_score_docker_limits_apply_to_the_prediction_set_only(self):
        import score_docker
        self.assertEqual(score_docker.cpu_limits([], ["matplotlib__matplotlib-23913", "a__a-1"]), {"matplotlib__matplotlib-23913": 0.5})
        self.assertEqual(score_docker.cpu_limits(["matplotlib__matplotlib-23913=0"], ["matplotlib__matplotlib-23913"]), {})
        with mock.patch.dict(score_docker.CPU_LIMITS, {"a__a-1": 0.5, "b__b-2": 0.25}, clear=True):
            self.assertEqual(score_docker.cpu_limits([], ["a__a-1", "c__c-3"]), {"a__a-1": 0.5})
            self.assertEqual(score_docker.cpu_limits(["a__a-1=0", "c__c-3=0.5"], ["a__a-1", "c__c-3"]), {"c__c-3": 0.5})


class GoldCheck(unittest.TestCase):
    def test_never_resolved_needs_enough_applied_patches_and_no_resolve(self):
        with tempfile.TemporaryDirectory() as d:
            for cell in range(3):
                p = Path(d) / f"cell{cell}"
                p.mkdir()
                rows = [{"instance_id": "a__a-1", "resolved": False, "patch_applied": True},
                        {"instance_id": "b__b-2", "resolved": cell == 1, "patch_applied": True},
                        {"instance_id": "c__c-3", "resolved": False, "patch_applied": False}]
                (p / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(gold_check.never_resolved(d, "2020-01-01", 3), ["a__a-1"])
            self.assertEqual(gold_check.never_resolved(d, "2020-01-01", 4), [])
            self.assertEqual(gold_check.never_resolved(d, "2999-01-01", 1), [])

    def test_summary_reads_the_harness_report(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d) / "logs" / "run_evaluation" / "gold" / "gold" / "a__a-1"
            r.mkdir(parents=True)
            (r / "report.json").write_text(json.dumps({"a__a-1": {"resolved": False, "patch_successfully_applied": True, "tests_status": {
                "FAIL_TO_PASS": {"success": ["t1"], "failure": []}, "PASS_TO_PASS": {"success": [], "failure": ["m::t2"]}}}}))
            (r / "test_output.txt").write_text("E  ssl.SSLError: [SSL: CERTIFICATE_VERIFY_FAILED]\n")
            arm = gold_check.summarize_arm(d)
            self.assertEqual(arm["a__a-1"]["p2p_fail"], ["m::t2"])
            self.assertEqual(arm["a__a-1"]["cert_verify_failed"], 1)
            self.assertFalse(arm["a__a-1"]["resolved"])


if __name__ == "__main__":
    unittest.main()
