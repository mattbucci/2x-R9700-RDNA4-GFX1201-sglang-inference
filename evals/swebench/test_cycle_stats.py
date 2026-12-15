"""cycle_stats.py on a run directory and a session store laid out in a temp directory: the join of an instance to
its session file by tree hash and rollout window, the cycle the M4 counter finds in it, and the outcome class.
No server, no model."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cycle_stats as cs  # noqa: E402


def turn(calls, seconds=2.0, out=20, reasoning=0):
    blocks = [{"type": "toolCall", "name": n, "arguments": a} for n, a in calls]
    return {"type": "message", "message": {"role": "assistant", "content": blocks, "stopReason": "toolUse",
                                           "duration": int(seconds * 1000),
                                           "usage": {"input": 100, "output": out, "reasoningTokens": reasoning}}}


def lay_out(tmp: Path, sessions: dict) -> tuple[str, str]:
    """sessions: instance -> (tree hash, seconds, resolved, patch, turns, seconds before the log's end the file starts)"""
    run, store, now = tmp / "run", tmp / "store", time.time()
    (run / "logs").mkdir(parents=True)
    preds, scores = [], []
    for iid, (tree, seconds, resolved, patch, turns, offset) in sessions.items():
        log = run / "logs" / f"{iid}.log"
        log.write_text(f"# command\ndocker run -e tree=/work/repo-{tree} x\n# elapsed {seconds}s\n"
                       f"# returncode {124 if seconds >= 1800 else 0}\n")
        os.utime(log, (now, now))
        d = store / f"--work-repo-{tree}--"
        d.mkdir(parents=True, exist_ok=True)
        name = time.strftime("%Y-%m-%dT%H-%M-%S", time.gmtime(now - offset)) + "-000Z_abc.jsonl"
        (d / name).write_text("".join(json.dumps(t) + "\n" for t in turns))
        preds.append({"instance_id": iid, "model_patch": "diff --git a/x b/x\n" if patch else ""})
        scores.append({"instance_id": iid, "resolved": resolved})
    (run / "predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in preds))
    (run / "scores.jsonl").write_text("".join(json.dumps(s) + "\n" for s in scores))
    return str(run), str(store)


def test_cycle_join_and_outcome_classes(tmp_path):
    alternating = [turn([("bash", {"command": "git diff" if i % 2 else "sed -n '35,35p' compiler.py", "i": f"try {i}"})])
                   for i in range(14)]
    distinct = [turn([("read", {"path": f"f{i}.py"})], reasoning=15) for i in range(14)]
    run, store = lay_out(tmp_path, {
        "a__a-1": ("aaaa1111", 1800.0, False, False, alternating, 1795),   # wall, empty patch, in a cycle
        "b__b-2": ("bbbb2222", 600.0, True, True, distinct, 590),          # finished, resolved, no cycle
        "c__c-3": ("cccc3333", 600.0, False, True, distinct, 5000),        # session file from an earlier lane
    })
    rows, join = cs.lane(run, cs.store_index(store))
    assert join == {"several_session_files": 0, "no_session_file": 1}
    assert set(rows) == {"a__a-1", "b__b-2"}
    a, b = rows["a__a-1"], rows["b__b-2"]
    assert (a["cls"], a["cycle"], a["period"]) == ("at the wall, empty patch", 14, 2)
    assert a["cycle_request_s"] == a["request_s"] == 28.0
    assert (b["cls"], b["cycle"], b["reasoning_share"]) == ("resolved, finished", 0, 0.75)
    s = cs.summary(rows)
    assert s["totals"]["with_cycle"] == 1 and s["totals"]["cycle_at_the_wall"] == 1
    assert s["by_outcome"]["at the wall, empty patch"]["turns_in_cycles"] == 14
    assert cs.verdict(a) == {"verdict": "empty", "at_wall": True, "seconds": 1800, "cycle": 14}
    assert cs.verdict(b)["verdict"] == "resolved" and cs.verdict(None) is None


def test_intent_text_does_not_hide_a_repeat(tmp_path):
    same = [turn([("eval", {"code": "print(1)", "intent": f"attempt {i}"})]) for i in range(12)]
    run, store = lay_out(tmp_path, {"d__d-4": ("dddd4444", 900.0, False, True, same, 890)})
    rows, _ = cs.lane(run, cs.store_index(store))
    assert (rows["d__d-4"]["cycle"], rows["d__d-4"]["period"], rows["d__d-4"]["cls"]) == (12, 1, "unresolved, finished")
