#!/usr/bin/env python3
"""CPU contract of the top-level `enable_thinking` request field (patch 168): which chat-template kwargs a chat
request ends up with.

    python scripts/test/test_enable_thinking_request_field.py   # SGLANG_DIR selects the tree (default /data/sgl-v100)

oh-my-pi sends `enable_thinking: false` at the top level of the request for `--thinking=off`, next to
`chat_template_kwargs: {"preserve_thinking": true}`. Stock SGLang reads the switch from the template kwargs only,
so that request kept thinking. Run with the serving environment's Python; no server and no GPU are used.
"""

import os
import pathlib
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
TREE = pathlib.Path(os.environ.get("SGLANG_DIR", "/data/sgl-v100"))
sys.path.insert(0, str(TREE / "python"))

from sglang.srt.entrypoints.openai import protocol  # noqa: E402

MESSAGES = [{"role": "user", "content": "hi"}]
OFF = {"thinking": False, "enable_thinking": False}
ON = {"thinking": True, "enable_thinking": True}


def kwargs_of(**extra):
    request = protocol.ChatCompletionRequest.model_validate(dict(model="x", messages=MESSAGES, **extra))
    return request.chat_template_kwargs


class EnableThinkingField(unittest.TestCase):
    def test_tree_under_test(self):
        self.assertTrue(str(pathlib.Path(protocol.__file__).resolve()).startswith(str(TREE.resolve())), protocol.__file__)

    def test_false_alone_turns_thinking_off(self):
        self.assertEqual(kwargs_of(enable_thinking=False), OFF)

    def test_omp_thinking_off_request(self):
        got = kwargs_of(enable_thinking=False, preserve_thinking=True, chat_template_kwargs={"preserve_thinking": True})
        self.assertEqual(got, {"preserve_thinking": True, **OFF})

    def test_omp_default_request_is_untouched(self):
        # True must not be written into the kwargs: there it would outrank a server default that turns thinking off.
        got = kwargs_of(enable_thinking=True, preserve_thinking=True, chat_template_kwargs={"preserve_thinking": True})
        self.assertEqual(got, {"preserve_thinking": True})

    def test_no_field_no_kwargs(self):
        self.assertIsNone(kwargs_of())

    def test_an_effort_outranks_the_field(self):
        self.assertEqual(kwargs_of(enable_thinking=False, reasoning_effort="high"), ON)

    def test_thinking_type_outranks_the_field(self):
        self.assertEqual(kwargs_of(enable_thinking=False, thinking={"type": "enabled"}), ON)

    def test_template_kwargs_outrank_the_field(self):
        got = kwargs_of(enable_thinking=False, chat_template_kwargs={"enable_thinking": True})
        self.assertIs(got["enable_thinking"], True)

    def test_only_the_boolean_false_acts(self):
        self.assertIsNone(kwargs_of(enable_thinking="false"))
        self.assertIsNone(kwargs_of(enable_thinking=0))

    def test_effort_none_is_unchanged(self):
        self.assertEqual(kwargs_of(reasoning_effort="none"), OFF)

    def test_tokenize_request_carries_the_field(self):
        request = protocol.TokenizeRequest.model_validate(dict(model="x", messages=MESSAGES, enable_thinking=False))
        self.assertEqual(request.to_chat_completion_request().chat_template_kwargs, OFF)


if __name__ == "__main__":
    unittest.main(verbosity=2)
