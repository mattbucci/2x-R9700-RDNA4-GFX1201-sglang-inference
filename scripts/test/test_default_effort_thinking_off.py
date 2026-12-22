#!/usr/bin/env python3
"""CPU contract of a server default reasoning effort. A request that names an effort keeps it, and on Qwen4 a
request that turns thinking off does not inherit the default (the encoder rejects thinking off together with an
effort: HTTP 400).

v1.0.0 carries this as patch 170 (`_merge_default_chat_template_kwargs`). v1.0.1 settles it upstream in
`OpenAIServingChat._apply_request_defaults` for Qwen4 only: on other parsers a default effort still replaces the
effort a request names, because the template kwargs outrank the request field at render. No preset sets a default
effort, so that case is recorded here as an expected failure instead of a carried patch.

    python scripts/test/test_default_effort_thinking_off.py   # SGLANG_DIR selects the tree (default /data/sgl-v101)

Run with the serving environment's Python; no server and no GPU are used.
"""

import os
import pathlib
import sys
import types
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
TREE = pathlib.Path(os.environ.get("SGLANG_DIR", "/data/sgl-v101"))
sys.path.insert(0, str(TREE / "python"))

from sglang.srt.entrypoints.openai import protocol, serving_chat  # noqa: E402

DEFAULTS = {"reasoning_effort": "low"}
UPSTREAM = hasattr(serving_chat.OpenAIServingChat, "_apply_request_defaults")


def settle(parser="qwen4", defaults=DEFAULTS, **extra):
    """The effort the template renders and whether it renders thinking, after the tree's own default handling."""
    request = protocol.ChatCompletionRequest.model_validate(dict(model="x", messages=[{"role": "user", "content": "hi"}], **extra))
    if UPSTREAM:
        qwen4 = parser == "qwen4"
        stub = types.SimpleNamespace(
            default_chat_template_kwargs=defaults,
            is_minimax_m3=False,
            uses_qwen4_thinking_kwargs=qwen4,
            is_qwen4_tokenizer=qwen4,
            reasoning_parser=parser,
            _uses_mistral_common_tokenizer=False,
            template_manager=types.SimpleNamespace(reasoning_config=None),
            tokenizer_manager=types.SimpleNamespace(tokenizer=None),
        )
        serving_chat.OpenAIServingChat._apply_request_defaults(stub, request)
    else:
        serving_chat._merge_default_chat_template_kwargs(request, defaults, parser)
    ctk = dict(request.chat_template_kwargs or {})
    # Render order in both trees: the request field first, then the template kwargs over it.
    effort = ctk.get("reasoning_effort", request.reasoning_effort)
    return (None if effort == "off" else effort), ctk.get("enable_thinking"), ctk


class DefaultEffort(unittest.TestCase):
    def test_tree_under_test(self):
        self.assertTrue(str(pathlib.Path(serving_chat.__file__).resolve()).startswith(str(TREE.resolve())), serving_chat.__file__)

    def test_plain_request_gets_the_default(self):
        effort, thinking, _ = settle()
        self.assertEqual(effort, "low")
        self.assertIsNot(thinking, False)

    def test_omp_default_request_gets_the_default(self):
        effort, thinking, ctk = settle(enable_thinking=True, chat_template_kwargs={"preserve_thinking": True})
        self.assertEqual((effort, ctk.get("preserve_thinking")), ("low", True))
        self.assertIsNot(thinking, False)

    def test_thinking_off_in_kwargs_takes_no_effort(self):
        effort, thinking, _ = settle(chat_template_kwargs={"enable_thinking": False})
        self.assertEqual((effort, thinking), (None, False))

    def test_omp_thinking_off_request_takes_no_effort(self):
        effort, thinking, ctk = settle(enable_thinking=False, chat_template_kwargs={"preserve_thinking": True})
        self.assertEqual((effort, thinking, ctk.get("preserve_thinking")), (None, False, True))

    def test_a_named_effort_outranks_the_default(self):
        self.assertEqual(settle(reasoning_effort="high")[0], "high")

    def test_an_effort_in_the_kwargs_is_kept(self):
        self.assertEqual(settle(chat_template_kwargs={"reasoning_effort": "xhigh"})[0], "xhigh")

    def test_other_defaults_still_fill(self):
        effort, thinking, ctk = settle(defaults={"reasoning_effort": "low", "preserve_thinking": True}, chat_template_kwargs={"enable_thinking": False})
        self.assertEqual((effort, thinking, ctk.get("preserve_thinking")), (None, False, True))

    def test_other_parsers_keep_the_default_with_thinking_off(self):
        effort, thinking, _ = settle(parser="qwen3", chat_template_kwargs={"enable_thinking": False})
        self.assertEqual((effort, thinking), ("low", False))

    def test_no_defaults_no_effort(self):
        self.assertIsNone(settle(defaults={})[0])

    def test_a_named_effort_outranks_the_default_on_other_parsers(self):
        self.assertEqual(settle(parser="qwen3", reasoning_effort="high")[0], "high")

    if UPSTREAM:
        test_a_named_effort_outranks_the_default_on_other_parsers = unittest.expectedFailure(
            test_a_named_effort_outranks_the_default_on_other_parsers
        )


if __name__ == "__main__":
    unittest.main(verbosity=1)
