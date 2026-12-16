#!/usr/bin/env python3
"""rescore_merge.py: a partial rescoring folded into a cell's score files.

  cd evals/swebench && python -m unittest test_rescore_merge.py
"""
import json, sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rescore_merge  # noqa: E402
import aggregate_bakeoff  # noqa: E402


def report(resolved=(), unresolved=(), empty=(), error=()):
    ids = [*resolved, *unresolved, *empty, *error]
    return {"total_instances": len(ids), "submitted_instances": len(ids), "completed_instances": len(resolved) + len(unresolved),
            "resolved_instances": len(resolved), "unresolved_instances": len(unresolved), "empty_patch_instances": len(empty),
            "error_instances": len(error), "completed_ids": sorted([*resolved, *unresolved]), "incomplete_ids": [],
            "empty_patch_ids": list(empty), "submitted_ids": sorted(ids), "resolved_ids": list(resolved),
            "unresolved_ids": list(unresolved), "error_ids": list(error), "schema_version": 2}


def rows(rep):
    return [{"instance_id": i, "resolved": i in rep["resolved_ids"], "patch_applied": i in rep["completed_ids"], "scorer": "docker"}
            for i in rep["submitted_ids"]]


class Cell:
    def __init__(self, d, name="m-omp-v5"):
        self.run, self.new = Path(d) / name, Path(d) / "rescored"
        (self.run / "docker-score").mkdir(parents=True)
        (self.new / "docker-score").mkdir(parents=True)
        self.rep = report(resolved=["a-1"], unresolved=["b-2", "psf__requests-3"], empty=["c-4"], error=["d-5"])
        self.preds = [{"instance_id": i, "model_patch": "" if i == "c-4" else f"diff {i}"} for i in self.rep["submitted_ids"]]
        self.put(self.run, self.rep, self.preds, f"sglang__m.{name}.json")
        self.sub = report(resolved=["b-2", "psf__requests-3", "d-5"])
        new_rows = rows(self.sub)
        next(r for r in new_rows if r["instance_id"].startswith("psf__"))["httpbin"] = "local"
        self.put(self.new, self.sub, [p for p in self.preds if p["instance_id"] in self.sub["submitted_ids"]], f"sglang__m.{name}-r74.json", new_rows)

    @staticmethod
    def put(d, rep, preds, report_name, score_rows=None):
        (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (score_rows or rows(rep))))
        (d / "predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in preds))
        (d / "docker-score" / report_name).write_text(json.dumps(rep))


class Merge(unittest.TestCase):
    def test_rescored_instances_move_and_counts_follow(self):
        with tempfile.TemporaryDirectory() as d:
            c = Cell(d)
            self.assertEqual(rescore_merge.main([str(c.run), str(c.new), "--tag", "issue74"]), 0)
            rep = json.load(open(c.run / "docker-score" / "sglang__m.m-omp-v5.json"))
            self.assertEqual(rep["resolved_ids"], ["a-1", "b-2", "d-5", "psf__requests-3"])
            self.assertEqual((rep["resolved_instances"], rep["unresolved_instances"], rep["error_instances"], rep["empty_patch_instances"],
                              rep["completed_instances"], rep["total_instances"]), (4, 0, 0, 1, 4, 5))
            self.assertEqual(rep["rescored"], {"tag": "issue74", "instance_ids": ["b-2", "d-5", "psf__requests-3"]})
            got = {r["instance_id"]: r for r in rescore_merge.read_rows(c.run / "scores.jsonl")}
            self.assertTrue(got["d-5"]["resolved"] and got["d-5"]["patch_applied"] and got["d-5"]["rescored"] == "issue74")
            self.assertEqual(got["psf__requests-3"]["httpbin"], "local")
            self.assertNotIn("rescored", got["a-1"])
            # the originals are kept, and a second run changes nothing
            self.assertEqual(json.load(open(c.run / "docker-score" / "sglang__m.m-omp-v5.pre-issue74.json")), c.rep)
            self.assertEqual(sum(r["resolved"] for r in rescore_merge.read_rows(c.run / "scores.pre-issue74.jsonl")), 1)
            before = (c.run / "scores.jsonl").read_text()
            rescore_merge.main([str(c.run), str(c.new), "--tag", "issue74"])
            self.assertEqual((c.run / "scores.jsonl").read_text(), before)
            self.assertEqual(json.load(open(c.run / "docker-score" / "sglang__m.m-omp-v5.pre-issue74.json")), c.rep)

    def test_the_aggregator_reads_the_merged_cell(self):
        with tempfile.TemporaryDirectory() as d:
            c = Cell(d)
            rescore_merge.main([str(c.run), str(c.new), "--tag", "issue74"])
            s = aggregate_bakeoff._external_summary(c.run)   # raises when report and scores disagree
            self.assertEqual((s["resolved"], s["total_predictions"], s["unresolved"], s["error"]), (4, 5, 0, 0))
            self.assertEqual(s["rescored"], {"tag": "issue74", "instances": 3})
            out = aggregate_bakeoff.write_cell_json("m-v5", "omp", c.run, s, Path(d) / "quality", Path(d))
            self.assertEqual(json.loads(out.read_text())["rescored"], {"tag": "issue74", "instances": 3})

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            c = Cell(d)
            before = (c.run / "scores.jsonl").read_text()
            rescore_merge.main([str(c.run), str(c.new), "--tag", "issue74", "--dry-run"])
            self.assertEqual((c.run / "scores.jsonl").read_text(), before)
            self.assertFalse((c.run / "scores.pre-issue74.jsonl").exists())

    def test_a_different_patch_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            c = Cell(d)
            (c.new / "predictions.jsonl").write_text(json.dumps({"instance_id": "b-2", "model_patch": "another diff"}) + "\n")
            with self.assertRaises(SystemExit) as e:
                rescore_merge.main([str(c.run), str(c.new), "--tag", "issue74"])
            self.assertIn("differ", str(e.exception))

    def test_a_lost_resolve_needs_the_flag(self):
        with tempfile.TemporaryDirectory() as d:
            c = Cell(d)
            sub = report(unresolved=["a-1"])
            Cell.put(c.new, sub, [p for p in c.preds if p["instance_id"] == "a-1"], "sglang__m.m-omp-v5-r74.json")
            with self.assertRaises(SystemExit) as e:
                rescore_merge.main([str(c.run), str(c.new), "--tag", "issue74"])
            self.assertIn("resolved before, not after", str(e.exception))
            self.assertFalse((c.run / "scores.pre-issue74.jsonl").exists())
            self.assertEqual(rescore_merge.main([str(c.run), str(c.new), "--tag", "issue74", "--allow-lost"]), 0)

    def test_an_instance_outside_the_cell_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            c = Cell(d)
            sub = report(resolved=["z-9"])
            Cell.put(c.new, sub, [], "sglang__m.m-omp-v5-r74.json")
            with self.assertRaises(SystemExit):
                rescore_merge.main([str(c.run), str(c.new), "--tag", "issue74"])


if __name__ == "__main__":
    unittest.main()
