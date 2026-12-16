"""Offline checks for scripts/bench/branch_turn_probe.py: how each arm builds a turn, and which turns count as a
re-read of the prefix."""
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/bench"))
spec = importlib.util.spec_from_file_location("branch_turn_probe", ROOT / "scripts/bench/branch_turn_probe.py")
btp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(btp)

PREFIX = [{"role": "user", "content": "doc"}, {"role": "assistant", "content": "ok"}]


def test_append_extends_the_history_and_the_other_arms_restart_from_the_prefix():
    history = PREFIX + [{"role": "user", "content": "t1"}, {"role": "assistant", "content": "r1"}]
    for arm in ("append", "append-abort"):
        got = btp.turn_messages(arm, history, PREFIX, "S2", "S1")
        assert got[:4] == history and got[4]["content"].startswith("S2") and len(got) == 5
    for arm in ("branch", "branch-abort"):
        got = btp.turn_messages(arm, history, PREFIX, "S2", "S1")
        assert got[:2] == PREFIX and got[2]["content"].startswith("S2") and len(got) == 3
    got = btp.turn_messages("repeat", history, PREFIX, "S2", "S1")
    assert got[:2] == PREFIX and got[2]["content"].startswith("S1") and len(got) == 3


def test_turn_building_does_not_mutate_its_inputs():
    history = list(PREFIX)
    btp.turn_messages("append", history, PREFIX, "S", "S")
    assert history == PREFIX and len(PREFIX) == 2


def test_verdict_counts_a_turn_over_half_of_the_cold_time_as_a_reread():
    rows = [{"turn": 1, "ttft_s": 0.5}, {"turn": 2, "ttft_s": 24.0}, {"turn": 3, "ttft_s": 0.6},
            {"turn": 4, "ttft_s": None}, {"turn": 5, "ttft_s": 12.6}]
    v = btp.verdict(rows, cold_s=25.0)
    assert v == {"n_turns": 5, "measured": 4, "rereads": 2, "reread_turns": [2, 5], "ttft_s": [0.5, 24.0, 0.6, None, 12.6]}


def test_an_arm_may_carry_a_length():
    assert btp.parse_arm("branch") == ("branch", None)
    assert btp.parse_arm("branch:1536") == ("branch", 1536)
    assert btp.parse_arm("branch-abort:320") == ("branch-abort", 320)
    try:
        btp.parse_arm("fork:3")
    except SystemExit as e:
        assert "unknown arm" in str(e)
    else:
        raise AssertionError("an unknown arm was accepted")
