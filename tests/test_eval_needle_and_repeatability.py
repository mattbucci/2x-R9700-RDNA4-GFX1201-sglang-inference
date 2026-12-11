"""Offline checks for scripts/eval/eval_and_chart.py: the needle's per-length filler, the needle-only re-measure of
an existing result file, the chart's reading of a capped-filler section, and prompts that repeat between runs."""
import importlib.util
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("eac_needle", ROOT / "scripts/eval/eval_and_chart.py")
eac = importlib.util.module_from_spec(spec)
sys.modules["eac_needle"] = eac
spec.loader.exec_module(eac)

OLD = {
    "tag": "Model-X",
    "timestamp": "2026-04-17 23:15",
    "max_context": 32768,
    "mc_mode": "no_think",
    "he_mode": "chat",
    "mmlu": {"accuracy": 0.8, "total": 200},
    "humaneval": {"pass_rate": 0.9, "total": 30},
    "labbench": {"_overall": {"accuracy": 0.4}},
    "needle": {"results": [{"context": 1024, "found": True}, {"context": 4096, "found": True}], "score": 1.0},
}


class Reply:
    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


class Server:
    """Stands in for the chat endpoint: answers with the password when the prompt holds it."""

    def __init__(self, fail_at=(), refuse_at=(), blind_at=()):
        self.bodies = []
        self.fail_at, self.refuse_at, self.blind_at = set(fail_at), set(refuse_at), set(blind_at)

    def post(self, url, json=None, timeout=None):
        self.bodies.append(json)
        prompt = json["messages"][0]["content"]
        n = len(self.bodies) - 1
        if n in self.fail_at:
            raise ConnectionError("server went away")
        if n in self.refuse_at:
            return Reply({"object": "error", "message": "prompt is longer than the served context"})
        found = "BANANA42" in prompt and n not in self.blind_at
        return Reply({
            "choices": [{"message": {"content": "BANANA42" if found else "I do not know."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": 5},
        })

    def get(self, url, timeout=None):
        return Reply({"data": [{"max_model_len": 131072}]})


@pytest.fixture
def served(tmp_path, monkeypatch):
    server = Server()
    monkeypatch.setattr(eac.requests, "post", lambda *a, **k: server.post(*a, **k))
    monkeypatch.setattr(eac.requests, "get", lambda *a, **k: server.get(*a, **k))
    monkeypatch.setattr(eac, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(eac, "NEEDLE_NO_THINK", False)
    (tmp_path / "Model-X.json").write_text(json.dumps(OLD, indent=2))
    return server, tmp_path / "Model-X.json"


def test_each_length_gets_its_own_prompt_with_the_needle_in_the_middle(served):
    server, _ = served
    eac.needle_eval("http://localhost:1/v1/chat/completions", [1024, 4096, 16384, 65536], max_tokens=1024)
    prompts = [b["messages"][0]["content"] for b in server.bodies]
    lengths = [len(p) for p in prompts]
    # the capped filler made every prompt past the second the same length
    assert lengths == sorted(set(lengths))
    for ctx, prompt in zip([1024, 4096, 16384, 65536], prompts):
        assert ctx * 4 <= len(prompt) < ctx * 4 + 100
        at = prompt.index("BANANA42") / len(prompt)
        assert 0.45 < at < 0.55
    assert all(b["max_tokens"] == 512 and b["temperature"] == 0 for b in server.bodies)


def test_rows_record_tokens_and_finish_reason(served):
    section = eac.needle_eval("http://localhost:1/v1/chat/completions", [1024, 4096], max_tokens=1024)
    assert section["haystack"] == "full" and section["score"] == 1.0
    assert section["thinking"] == "template default"
    for row in section["results"]:
        assert row["found"] and row["prompt_tokens"] > 0
        assert row["finish_reason"] == "stop" and row["completion_tokens"] == 5
        assert "error" not in row


def test_thinking_is_left_to_the_template_unless_asked(served, monkeypatch):
    server, _ = served
    eac.needle_eval("http://localhost:1/v1/chat/completions", [1024], max_tokens=1024)
    assert "chat_template_kwargs" not in server.bodies[0]
    monkeypatch.setattr(eac, "NEEDLE_NO_THINK", True)
    section = eac.needle_eval("http://localhost:1/v1/chat/completions", [1024], max_tokens=1024)
    assert server.bodies[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert section["thinking"] == "off"


def test_a_refused_request_carries_the_reason_and_no_token_count(served):
    server, _ = served
    server.refuse_at = {1}
    section = eac.needle_eval("http://localhost:1/v1/chat/completions", [1024, 65536], max_tokens=1024)
    refused = section["results"][1]
    assert refused["found"] is False and refused["prompt_tokens"] is None
    assert "longer than the served context" in refused["error"]


def test_needle_only_replaces_the_needle_section_and_nothing_else(served):
    server, path = served
    eac.run_needle_only(1, "Model-X", [1024, 4096, 16384, 65536])
    new = json.loads(path.read_text())
    for key in OLD:
        if key != "needle":
            assert new[key] == OLD[key], key
    assert set(new) == set(OLD)
    assert new["needle"]["haystack"] == "full"
    assert [r["context"] for r in new["needle"]["results"]] == [1024, 4096, 16384, 65536]
    assert new["needle"]["score"] == 1.0 and new["needle"]["measured"]
    assert len(server.bodies) == 4


def test_needle_only_records_a_real_miss(served):
    server, path = served
    server.blind_at = {3}
    eac.run_needle_only(1, "Model-X", [1024, 4096, 16384, 65536])
    section = json.loads(path.read_text())["needle"]
    assert [r["found"] for r in section["results"]] == [True, True, True, False]
    assert section["score"] == 0.75


@pytest.mark.parametrize("how", ["fail_at", "refuse_at"])
def test_needle_only_leaves_the_file_alone_when_a_request_fails(served, how):
    server, path = served
    setattr(server, how, {2})
    before = path.read_bytes()
    with pytest.raises(SystemExit) as stop:
        eac.run_needle_only(1, "Model-X", [1024, 4096, 16384, 65536])
    assert "16384" in str(stop.value) and "left as it was" in str(stop.value)
    assert path.read_bytes() == before


def test_needle_only_needs_an_existing_result_file(served):
    with pytest.raises(SystemExit) as stop:
        eac.run_needle_only(1, "No-Such-Tag", [1024])
    assert "existing result file" in str(stop.value)


def test_a_capped_section_reads_as_not_measured():
    assert eac.needle_score(OLD) is None
    assert eac.needle_score({"tag": "t"}) is None
    assert eac.needle_score({"needle": {"haystack": "full", "results": [], "score": 0.0}}) is None
    full = {"needle": {"haystack": "full", "results": [{"context": 1024, "found": False}], "score": 0.0}}
    assert eac.needle_score(full) == 0.0
    marked = {"needle": dict(OLD["needle"], haystack="capped")}
    assert eac.needle_score(marked) is None


def test_a_full_eval_keeps_a_needle_section_measured_first(served, monkeypatch):
    server, path = served
    path.write_text(json.dumps({"tag": "Model-X"}))
    eac.run_needle_only(1, "Model-X", [1024, 4096])
    needle = json.loads(path.read_text())["needle"]
    asked = len(server.bodies)
    monkeypatch.setattr(eac, "mmlu_eval", lambda *a, **k: {"correct": 9, "total": 10, "accuracy": 0.9})
    monkeypatch.setattr(eac, "humaneval_eval", lambda *a, **k: {"passed": 3, "total": 3, "pass_rate": 1.0})
    monkeypatch.setattr(eac, "labbench_suite", lambda *a, **k: {"_overall": {"correct": 1, "total": 2, "accuracy": 0.5}})
    eac.run_eval(1, "Model-X", needle_lengths=[1024, 4096])
    done = json.loads(path.read_text())
    assert done["needle"] == needle and len(server.bodies) == asked
    assert done["mmlu"]["accuracy"] == 0.9 and done["labbench"]["_overall"]["accuracy"] == 0.5
    assert done["max_context"] == 131072 and done["tag"] == "Model-X"


def test_a_full_eval_re_measures_a_capped_needle_section(served, monkeypatch):
    server, path = served

    def cached(*a, **k):
        raise AssertionError("a section that is already in the file was run again")

    for name in ("mmlu_eval", "humaneval_eval", "labbench_suite"):
        monkeypatch.setattr(eac, name, cached)
    monkeypatch.setattr(eac, "HE_CHAT", True)  # the condition the stored HumanEval cell was measured under
    eac.run_eval(1, "Model-X", needle_lengths=[1024, 4096, 16384])
    section = json.loads(path.read_text())["needle"]
    assert section["haystack"] == "full" and len(section["results"]) == 3 and len(server.bodies) == 3


def test_lab_bench_options_keep_one_order_in_every_process():
    # hash() of a string is salted per process; this order is pinned, so a salted seed fails here on most runs
    question = "Which restriction enzyme leaves a 5' overhang?"
    order = eac.shuffled_options(question, "EcoRI", ["SmaI", "EcoRV", "PvuII", "HpaI"])
    assert order == ["SmaI", "PvuII", "HpaI", "EcoRV", "EcoRI"]
    assert eac.shuffled_options(question, "EcoRI", ["SmaI", "EcoRV", "PvuII", "HpaI"]) == order
    assert sorted(eac.shuffled_options("another question", "a", ["b", "c"])) == ["a", "b", "c"]


def test_lab_bench_prompts_repeat_across_processes(tmp_path):
    import subprocess

    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('eac_sub', {str(ROOT / 'scripts/eval/eval_and_chart.py')!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "print(m.shuffled_options('Which codon starts translation?', 'AUG', ['UAA', 'UAG', 'UGA', 'GUG', 'CUG']))\n"
    )
    seen = set()
    for seed in ("1", "2", "3"):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                             env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"})
        seen.add(out.stdout.strip())
    assert len(seen) == 1, seen
