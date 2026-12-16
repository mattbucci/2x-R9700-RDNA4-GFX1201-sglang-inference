#!/usr/bin/env python3
"""pair_mcnemar.py: the exact test and the pairing on common instances."""
import json, sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair_mcnemar as pm  # noqa: E402


class Exact(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(pm.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(pm.mcnemar_exact(5, 5), 1.0)
        self.assertAlmostEqual(pm.mcnemar_exact(1, 0), 1.0)          # 2 * 1/2
        self.assertAlmostEqual(pm.mcnemar_exact(0, 5), 2 / 32)       # 2 * (1/2)^5
        self.assertAlmostEqual(pm.mcnemar_exact(25, 18), pm.mcnemar_exact(18, 25))
        self.assertAlmostEqual(pm.mcnemar_exact(25, 18), 0.3604, places=3)   # the Qwopus pair before issue 74

    def test_pairs_on_common_instances_only(self):
        ra = {"a": True, "b": False, "c": True, "only-a": True}
        rb = {"a": True, "b": True, "c": False, "only-b": True}
        r = pm.compare(ra, rb)
        self.assertEqual((r["paired"], r["a_resolved"], r["b_resolved"], r["both"], r["a_only"], r["b_only"]), (3, 2, 2, 1, 1, 1))

    def test_cli_writes_json(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for cell, res in (("x", [1, 1, 0]), ("y", [1, 0, 0])):
                (d / cell).mkdir()
                (d / cell / "scores.jsonl").write_text("".join(json.dumps({"instance_id": f"i{n}", "resolved": bool(v)}) + "\n" for n, v in enumerate(res)))
            self.assertEqual(pm.main([str(d), "x:y", "--json", str(d / "out.json")]), 0)
            out = json.loads((d / "out.json").read_text())
            self.assertEqual((out[0]["a"], out[0]["a_only"], out[0]["b_only"], out[0]["mcnemar_exact_p"]), ("x", 1, 0, 1.0))


if __name__ == "__main__":
    unittest.main()
