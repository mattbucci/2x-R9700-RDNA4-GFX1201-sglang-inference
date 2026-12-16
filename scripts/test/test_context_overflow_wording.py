#!/usr/bin/env python3
"""Every context-limit 400 the server raises must read as a context overflow to oh-my-pi (issue 75).

oh-my-pi decides from the text of an error whether the context overflowed; on a match it compacts the
history and sends the turn again, otherwise the session ends. The list below is `packages/ai/src/error/flags.ts`
of the pinned oh-my-pi 18.12.2, read from the installed binary. The messages are rendered from the server's
own source (the f-strings of the two length checks), so a reworded upstream message fails here.

Run: SGLANG_DIR=/data/sgl-v100 python -m unittest scripts/test/test_context_overflow_wording.py
"""
import ast, os, re, unittest

OMP_OVERFLOW_PATTERNS = [
    r"prompt is too long",
    r"input is too long for requested model",
    r"exceeds the context window",
    r"input token count.*exceeds the maximum",
    r"maximum prompt length is \d+",
    r"reduce the length of the messages",
    r"maximum context length is \d+ tokens",
    r"exceeds the available context size",
    r"\bprompt\s*\(\s*\d+\s+tokens\s*\)\s*\+\s*max\s+tokens\s*\(\s*\d+\s*\)\s+exceeds\s+the\s+context\s*\(\s*\d+\s*\)",
    r"\bprompt\s*\(\s*\d+\s+tokens\s*\)\s+leaves\s+no\s+room\s+to\s+answer\s+in\s+the\s+context\s*\(\s*\d+\s*\)",
    r"requested tokens?.*exceed.*context (window|length|size)",
    r"context (window|length|size).*(exceeded|overflow|too small)",
    r"(prompt|input).*(too long|too large).*(context|n_ctx)",
    r"requested tokens?.*(exceeds?|greater than).*(n_ctx|context)",
    r"greater than the context length",
    r"context window exceeds limit",
    r"exceeded model token limit",
    r"context[_ ]length[_ ]exceeded",
    r"too many tokens",
    r"token limit exceeded",
    r"request_too_large[^\n]*\btokens?\b",
    r"\btokens?\b[^\n]*request_too_large",
    r"model_context_window_exceeded",
    r"prompt filled the context window",
    r"exceeds the limit of \d+ tokens?\b",
    r"chat history exceeds the \d+-message limit",
]
_PATTERNS = [re.compile(p, re.I) for p in OMP_OVERFLOW_PATTERNS]
MANAGERS = os.path.join(os.environ.get("SGLANG_DIR", "/data/sgl-v100"), "python/sglang/srt/managers")
LIMIT_WORDS = ("context length", "maximum allowed length")


def is_overflow(message: str) -> bool:
    return any(p.search(message) for p in _PATTERNS)


def _render(node) -> str:
    """The text of an f-string with every placeholder replaced by a number."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "65536" for v in node.values)
    return ""


def raised_limit_messages(path: str) -> list:
    """Messages of the length checks that reach the client: ValueError arguments and `error_msg` values."""
    tree, out = ast.parse(open(path).read()), []
    for node in ast.walk(tree):
        text = ""
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and node.exc.args:
            text = _render(node.exc.args[0])
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "error_msg" for t in node.targets):
            text = _render(node.value)
        if text and any(w in text for w in LIMIT_WORDS):
            out.append(text)
    return out


class ContextOverflowWording(unittest.TestCase):
    def test_pattern_list_sanity(self):
        self.assertEqual(len(OMP_OVERFLOW_PATTERNS), 26)
        self.assertTrue(is_overflow("This model's maximum context length is 65536 tokens."))
        self.assertFalse(is_overflow("The input (66518 tokens) is longer than the model's context length (65536 tokens)."))
        self.assertFalse(is_overflow("Model only supports text input"))

    def test_tokenizer_manager_limit_errors_read_as_overflow(self):
        msgs = raised_limit_messages(os.path.join(MANAGERS, "tokenizer_manager.py"))
        self.assertGreaterEqual(len(msgs), 2, msgs)   # input over the context, input plus max_new_tokens over it
        for m in msgs:
            self.assertTrue(is_overflow(m), m)

    def test_scheduler_limit_error_reads_as_overflow(self):
        msgs = raised_limit_messages(os.path.join(MANAGERS, "utils.py"))
        self.assertGreaterEqual(len(msgs), 1, msgs)
        for m in msgs:
            self.assertTrue(is_overflow(m), m)


if __name__ == "__main__":
    unittest.main()
