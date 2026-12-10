#!/usr/bin/env python3
"""CPU contract of the post-warmup GC freeze (patch 169): a refused connection is retried until the listener accepts.

    python scripts/test/test_freeze_gc_startup_retry.py   # SGLANG_DIR selects the tree (default /data/sgl-v100)

SGLang freezes the garbage collector of every server process by posting `/freeze_gc` to its own port at startup.
With `--skip-server-warmup` nothing has waited for the HTTP listener first, so in about 1 boot of 10 on this rig the
post was refused and the freeze was skipped for the whole run (`post-warmup freeze_gc failed`, issue #68). Run with
the serving environment's Python; no model server and no GPU are used.
"""

import http.server
import os
import pathlib
import socket
import sys
import threading
import time
import types
import unittest
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
TREE = pathlib.Path(os.environ.get("SGLANG_DIR", "/data/sgl-v100"))
sys.path.insert(0, str(TREE / "python"))

import requests  # noqa: E402

from sglang.srt.entrypoints import http_server  # noqa: E402

URL = "http://127.0.0.1:1"


class Clock:
    """A clock that only moves when the code under test sleeps."""

    def __init__(self):
        self.now, self.sleeps = 1000.0, []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def ok_response():
    return types.SimpleNamespace(raise_for_status=lambda: None)


def run_freeze(post, key=None, url=URL):
    clock = Clock()
    serving = types.SimpleNamespace(admin_api_key=None, api_key=key)
    with mock.patch.object(http_server.requests, "post", post), mock.patch.object(
        http_server, "get_serving", lambda: serving
    ), mock.patch.object(http_server, "ssl_verify_of", lambda args: True), mock.patch.object(
        http_server.time, "sleep", clock.sleep
    ), mock.patch.object(http_server.time, "monotonic", clock.monotonic):
        http_server._freeze_gc_after_server_warmup(types.SimpleNamespace(url=lambda: url))
    return clock


class FreezeGcStartupRetry(unittest.TestCase):
    def test_tree_under_test(self):
        path = str(pathlib.Path(http_server.__file__).resolve())
        self.assertTrue(path.startswith(str(TREE.resolve())), path)

    def test_listener_up_posts_once(self):
        post = mock.Mock(return_value=ok_response())
        with self.assertNoLogs(http_server.logger, level="WARNING"):
            clock = run_freeze(post, key="k")
        self.assertEqual(post.call_count, 1)
        self.assertEqual(clock.sleeps, [])
        self.assertEqual(post.call_args.args, (URL + "/freeze_gc",))
        self.assertEqual(post.call_args.kwargs["headers"], {"Authorization": "Bearer k"})

    def test_refused_connection_is_retried_until_accepted(self):
        refused = requests.exceptions.ConnectionError("Connection refused")
        post = mock.Mock(side_effect=[refused, refused, ok_response()])
        with self.assertNoLogs(http_server.logger, level="WARNING"):
            clock = run_freeze(post)
        self.assertEqual(post.call_count, 3)
        self.assertEqual(len(clock.sleeps), 2)

    def test_listener_that_never_comes_up_warns_and_returns(self):
        post = mock.Mock(side_effect=requests.exceptions.ConnectionError("Connection refused"))
        with self.assertLogs(http_server.logger, level="WARNING") as logs:
            clock = run_freeze(post)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("post-warmup freeze_gc failed", logs.output[0])
        self.assertGreater(post.call_count, 10)
        self.assertLessEqual(sum(clock.sleeps), 60)

    def test_http_error_is_not_retried(self):
        def raise_http():
            raise requests.exceptions.HTTPError("401")

        post = mock.Mock(return_value=types.SimpleNamespace(raise_for_status=raise_http))
        with self.assertLogs(http_server.logger, level="WARNING"):
            clock = run_freeze(post)
        self.assertEqual(post.call_count, 1)
        self.assertEqual(clock.sleeps, [])

    def test_tls_and_proxy_errors_are_not_retried(self):
        for error in (requests.exceptions.SSLError("bad certificate"), requests.exceptions.ProxyError("proxy")):
            post = mock.Mock(side_effect=error)
            with self.assertLogs(http_server.logger, level="WARNING"):
                clock = run_freeze(post)
            self.assertEqual(post.call_count, 1, error)
            self.assertEqual(clock.sleeps, [])

    def test_read_timeout_is_not_retried(self):
        post = mock.Mock(side_effect=requests.exceptions.ReadTimeout("read timed out"))
        with self.assertLogs(http_server.logger, level="WARNING"):
            run_freeze(post)
        self.assertEqual(post.call_count, 1)

    def test_real_listener_that_starts_late_gets_one_post(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        serving = types.SimpleNamespace(admin_api_key=None, api_key=None)
        args = types.SimpleNamespace(url=lambda: f"http://127.0.0.1:{port}")
        with mock.patch.object(http_server, "get_serving", lambda: serving), mock.patch.object(
            http_server, "ssl_verify_of", lambda a: True
        ), self.assertNoLogs(http_server.logger, level="WARNING"):
            worker = threading.Thread(target=http_server._freeze_gc_after_server_warmup, args=(args,))
            worker.start()
            time.sleep(0.7)
            self.assertTrue(worker.is_alive(), "the freeze gave up before the listener was up")
            server = http.server.HTTPServer(("127.0.0.1", port), Handler)
            serve = threading.Thread(target=server.serve_forever, daemon=True)
            serve.start()
            worker.join(timeout=20)
            server.shutdown()
            server.server_close()
        self.assertFalse(worker.is_alive())
        self.assertEqual(seen, ["/freeze_gc"])


if __name__ == "__main__":
    unittest.main()
