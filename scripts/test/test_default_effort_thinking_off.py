#!/usr/bin/env python3
"""CPU contract of a server default reasoning effort (patch 170). A request that names an effort keeps it: the
template kwargs outrank the request field when the prompt is rendered, so the default was replacing it. On Qwen4 a
request that turns thinking off does not inherit the default, because the encoder rejects thinking off together
with an effort (HTTP 400 before the patch).

    python scripts/test/test_default_effort_thinking_off.py   # SGLANG_DIR selects the tree (default /data/sgl-v100)

Run with the serving environment's Python; no server and no GPU are used.
"""

import os
import pathlib
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
TREE = pathlib.Path(os.environ.get("SGLANG_DIR", "/data/sgl-v100"))
sys.path.insert(0, str(TREE / "python"))

from sglang.srt.entrypoints.openai import protocol, serving_chat  # noqa: E402

DEFAULTS = {"reasoning_effort": "low"}


def merged(parser="qwen4", defaults=DEFAULTS, **extra):
    request = protocol.ChatCompletionRequest.model_validate(dict(model="x", messages=[{"role": "user", "content": "hi"}], **extra))
    serving_chat._merge_default_chat_template_kwargs(request, defaults, parser)
    return request.chat_template_kwargs, request.reasoning_effort


class DefaultEffort(unittest.TestCase):
    def test_tree_under_test(self):
        self.assertTrue(str(pathlib.Path(serving_chat.__file__).resolve()).startswith(str(TREE.resolve())), serving_chat.__file__)

    def test_plain_request_gets_the_default(self):
        self.assertEqual(merged(), ({"reasoning_effort": "low"}, "low"))

    def test_omp_default_request_gets_the_default(self):
        ctk, effort = merged(enable_thinking=True, chat_template_kwargs={"preserve_thinking": True})
        self.assertEqual((ctk, effort), ({"preserve_thinking": True, "reasoning_effort": "low"}, "low"))

    def test_thinking_off_in_kwargs_takes_no_effort(self):
        ctk, effort = merged(chat_template_kwargs={"enable_thinking": False})
        self.assertNotIn("reasoning_effort", ctk)
        self.assertIsNone(effort)

    def test_omp_thinking_off_request_takes_no_effort(self):
        ctk, effort = merged(enable_thinking=False, chat_template_kwargs={"preserve_thinking": True})
        self.assertIs(ctk.get("enable_thinking"), False)
        self.assertNotIn("reasoning_effort", ctk)
        self.assertIsNone(effort)

    def test_a_named_effort_outranks_the_default(self):
        ctk, effort = merged(reasoning_effort="high")
        self.assertEqual(effort, "high")
        self.assertNotIn("reasoning_effort", ctk or {})

    def test_a_named_effort_outranks_the_default_on_other_parsers(self):
        ctk, effort = merged(parser="qwen3", reasoning_effort="high")
        self.assertEqual(effort, "high")
        self.assertNotIn("reasoning_effort", ctk or {})

    def test_an_effort_in_the_kwargs_is_kept(self):
        ctk, effort = merged(chat_template_kwargs={"reasoning_effort": "xhigh"})
        self.assertEqual((ctk["reasoning_effort"], effort), ("xhigh", "xhigh"))

    def test_other_defaults_still_fill(self):
        ctk, _ = merged(defaults={"reasoning_effort": "low", "preserve_thinking": True}, chat_template_kwargs={"enable_thinking": False})
        self.assertEqual(ctk, {"enable_thinking": False, "preserve_thinking": True})

    def test_other_parsers_are_untouched(self):
        ctk, effort = merged(parser="qwen3", chat_template_kwargs={"enable_thinking": False})
        self.assertEqual((ctk.get("reasoning_effort"), effort), ("low", "low"))

    def test_no_defaults_no_change(self):
        self.assertEqual(merged(defaults={}), (None, None))


if __name__ == "__main__":
    unittest.main(verbosity=1)
