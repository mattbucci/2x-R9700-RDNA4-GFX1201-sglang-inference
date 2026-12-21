#!/usr/bin/env python3
"""Unit tests for the video keyword rule of the capability validator."""

import pathlib
import sys
import unittest

EVAL_DIR = pathlib.Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(EVAL_DIR))

import validate_capabilities as vc  # noqa: E402


class VideoVerdictTest(unittest.TestCase):
    def test_the_moving_red_circle_passes(self):
        for text in (
            "a red circle moves from left to right.",
            "the ball slides across the screen",
            "a small dot travels to the right",
            "red circles moving right",
        ):
            ok, hits = vc._video_verdict(text)
            self.assertTrue(ok, text)
            self.assertTrue(hits)

    def test_a_substring_is_not_a_hit(self):
        # Served answer of a checkpoint without video input.
        ok, hits = vc._video_verdict("a woman and a man dance together in a ballroom.")
        self.assertFalse(ok)
        self.assertEqual(hits, [])
        ok, hits = vc._video_verdict("the scene is centered on a colored stage")
        self.assertFalse(ok)

    def test_motion_words_alone_do_not_pass(self):
        ok, hits = vc._video_verdict("a person walks across a white stage to the right")
        self.assertFalse(ok)
        self.assertEqual(hits, ["right", "across"])


if __name__ == "__main__":
    unittest.main()
