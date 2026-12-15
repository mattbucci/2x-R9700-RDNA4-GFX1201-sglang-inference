"""The prediction patch keeps a session's work: commits, binary files, stashes (docker_sandbox.sh user phase).

Runs the user phase of docker_sandbox.sh outside a container (WORK_DIR and SANDBOX_OUT point at temporary
directories), with a shell script standing in for the agent, then reads the capture back the way
run_rollouts.py does and applies it to a fresh copy of the start tree."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from patch_clean import clean_capture, clean_predictions, strip_binary_stubs
from run_rollouts import _read_capture_env, capture_diff

HERE = Path(__file__).resolve().parent
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false"]


def git(cwd, *args, check=True):
    return subprocess.run([*GIT, *args], cwd=cwd, capture_output=True, text=True, check=check)


class CaptureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.repo, self.out, self.fresh = root / "repo", root / "out", root / "fresh"
        for d in (self.repo, self.out):
            d.mkdir()
        (self.repo / "mod.py").write_text("def f():\n    return 1\n")
        (self.repo / "other.py").write_text("X = 1\n")
        git(self.repo, "init", "-q")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "base")
        subprocess.run(["cp", "-r", str(self.repo), str(self.fresh)], check=True)

    def tearDown(self):
        self.tmp.cleanup()

    def session(self, script, timeout=30):
        """Run `script` as the agent under the user phase; return (patch text, capture notes, log)."""
        env = {**os.environ, "WORK_DIR": str(self.repo), "SANDBOX_OUT": str(self.out),
               "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@localhost",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@localhost"}
        res = subprocess.run(["bash", str(HERE / "docker_sandbox.sh"), "--agent", "iid", str(timeout), "--",
                              "bash", "-c", script], env=env, capture_output=True, text=True)
        patch, notes = clean_capture((self.out / "model.diff").read_bytes())
        notes.update(_read_capture_env(self.out / "capture.env"))
        return patch, notes, res.stderr

    def applies(self, patch):
        """Strict `git apply` on a fresh copy of the start tree, the scorer's first attempt."""
        res = subprocess.run(["git", "apply", "--verbose", "-"], cwd=self.fresh, input=patch,
                             capture_output=True, text=True)
        return res.returncode == 0

    def test_plain_edit(self):
        patch, notes, _ = self.session("sed -i 's/return 1/return 2/' mod.py")
        self.assertEqual(notes, {})
        self.assertTrue(self.applies(patch))
        self.assertIn("return 2", (self.fresh / "mod.py").read_text())

    def test_committed_work_stays_in_the_patch(self):
        patch, notes, log = self.session(
            "sed -i 's/return 1/return 2/' mod.py && git add -A && git commit -q -m fix && echo 'Y = 2' >> other.py")
        self.assertEqual(notes, {"head_moved": True})
        self.assertIn("HEAD moved during the session", log)
        self.assertTrue(self.applies(patch))
        self.assertIn("return 2", (self.fresh / "mod.py").read_text())   # committed by the session
        self.assertIn("Y = 2", (self.fresh / "other.py").read_text())    # edited after the commit

    def test_commit_then_reset_is_one_patch(self):
        patch, notes, _ = self.session(
            "sed -i 's/return 1/return 2/' mod.py && git add -A && git commit -q -m tmp && git reset -q HEAD~1")
        self.assertEqual(notes, {})
        self.assertTrue(self.applies(patch))

    def test_binary_file_does_not_cost_the_source_change(self):
        patch, notes, _ = self.session(
            "sed -i 's/return 1/return 2/' mod.py && printf 'a\\0b\\0c' > build.pickle && mkdir -p d && printf '\\0\\1\\2\\377' > 'd/x y.bin'")
        self.assertEqual(sorted(notes["binary"]), ["build.pickle", "d/x y.bin"])
        self.assertNotIn("Binary files", patch)
        self.assertTrue(self.applies(patch))
        self.assertIn("return 2", (self.fresh / "mod.py").read_text())
        raw = (self.out / "model.diff").read_text(errors="replace")      # the raw capture keeps the stubs
        self.assertIn("Binary files", raw)
        self.assertFalse(self.applies(raw))

    def test_undecodable_text_file_is_dropped(self):
        # ASCII head, then bytes that are not UTF-8 and no NUL: git prints a raw byte hunk
        patch, notes, _ = self.session(
            "sed -i 's/return 1/return 2/' mod.py && { printf '# Sphinx inventory version 2\\n'; printf '\\xff\\xfe\\x9c\\xe9\\n'; } > objects.inv")
        self.assertEqual(notes, {"undecodable": ["objects.inv"]})
        self.assertTrue(self.applies(patch))
        self.assertIn("return 2", (self.fresh / "mod.py").read_text())

    def test_stash_left_is_recorded_not_applied(self):
        patch, notes, log = self.session("sed -i 's/return 1/return 2/' mod.py && git stash -q")
        self.assertEqual(patch, "")
        self.assertEqual(notes, {"stash_left": 1})
        self.assertIn("1 entry left by the session", log)
        self.assertIn("return 2", (self.out / "stash.diff").read_text())

    def test_wall_kill_keeps_the_capture(self):
        patch, notes, log = self.session("sed -i 's/return 1/return 2/' mod.py; sleep 30", timeout=1)
        self.assertIn("rc 124", log)
        self.assertEqual((self.out / "rc").read_text().strip(), "124")
        self.assertTrue(self.applies(patch))

    def test_host_mode_capture(self):
        start = git(self.repo, "rev-parse", "HEAD").stdout.strip()
        (self.repo / "mod.py").write_text("def f():\n    return 3\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "agent commit")
        (self.repo / "blob.bin").write_bytes(b"\0\1\2")
        patch, notes = capture_diff(self.repo, start)
        self.assertEqual(notes, {"binary": ["blob.bin"]})
        self.assertTrue(self.applies(patch))
        self.assertIn("return 3", (self.fresh / "mod.py").read_text())


class CleanTest(unittest.TestCase):
    TEXT = ("diff --git a/m.py b/m.py\nindex 1..2 100644\n--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-a\n+b\n")
    STUB = ("diff --git a/t.sqlite3 b/t.sqlite3\nnew file mode 100644\nindex 0000000..e69de29\n"
            "Binary files /dev/null and b/t.sqlite3 differ\n")
    GONE = ("diff --git a/old.png b/old.png\ndeleted file mode 100644\nindex e69de29..0000000\n"
            "Binary files a/old.png and /dev/null differ\n")

    def test_text_sections_are_kept_byte_for_byte(self):
        self.assertEqual(strip_binary_stubs(self.TEXT), (self.TEXT, []))
        self.assertEqual(strip_binary_stubs(self.STUB + self.TEXT + self.GONE), (self.TEXT, ["t.sqlite3", "old.png"]))
        self.assertEqual(strip_binary_stubs(self.TEXT + self.STUB + self.TEXT), (self.TEXT * 2, ["t.sqlite3"]))
        self.assertEqual(strip_binary_stubs(""), ("", []))

    def test_a_hunk_line_that_reads_like_a_stub_is_not_one(self):
        text = self.TEXT + "+Binary files a/x and b/x differ\n"
        self.assertEqual(strip_binary_stubs(text), (text, []))

    def test_clean_predictions(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "p.jsonl", Path(d) / "q.jsonl"
            rows = [{"instance_id": "a", "model_patch": self.TEXT + self.STUB},
                    {"instance_id": "b", "model_patch": self.TEXT}, {"instance_id": "c", "model_patch": ""}]
            src.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(clean_predictions(str(src), str(dst)), {"a": ["t.sqlite3"]})
            out = [json.loads(line) for line in dst.read_text().splitlines()]
            self.assertEqual([r["model_patch"] for r in out], [self.TEXT, self.TEXT, ""])


if __name__ == "__main__":
    unittest.main()
