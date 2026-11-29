"""
Tests for the coverage benchmark's metric math and its run worker.

The worker runs with mocked models; no keys or network.
"""

import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import coverage_bench as bench  # noqa: E402
from tests.test_coverage import _role_aware_factory  # noqa: E402

ITEMS = [{"id": f"M{i}", "text": f"item {i}"} for i in range(1, 5)]


def _turn(speaker, content="some words here"):
    return {"speaker": speaker, "content": content}


class TestScoring(unittest.TestCase):

    def test_argued_needs_two_speakers_and_a_challenge(self):
        turns = [_turn("a"), _turn("b"), _turn("c"), _turn("a")]
        labels = {
            1: [{"id": "M1", "act": "raise"}, {"id": "M2", "act": "raise"}],
            2: [{"id": "M1", "act": "challenge"}],          # M1 argued
            3: [{"id": "M2", "act": "support"}],            # M2 two speakers, no challenge
            4: [{"id": "M3", "act": "challenge"}],          # M3 one speaker only
        }
        m = bench.score_transcript(turns, ITEMS, labels)
        self.assertEqual(m["coverage@2"], 0.25)
        self.assertEqual(m["coverage@1"], 0.75)
        self.assertEqual(m["redundancy"], 0.0)
        self.assertEqual(m["off_map"], 0.0)

    def test_redundancy_counts_turns_on_already_argued_items(self):
        turns = [_turn("a"), _turn("b"), _turn("c"), _turn("d")]
        labels = {
            1: [{"id": "M1", "act": "raise"}],
            2: [{"id": "M1", "act": "challenge"}],
            3: [{"id": "M1", "act": "challenge"}],          # re-argues M1: redundant
            4: [{"id": "M999", "act": "raise"}],            # unknown id: off map
        }
        m = bench.score_transcript(turns, ITEMS, labels)
        self.assertAlmostEqual(m["redundancy"], 1 / 3)
        self.assertEqual(m["off_map"], 0.25)

    def test_voice_similarity_bounds(self):
        same = [_turn("a", "tariffs hurt farmers"), _turn("b", "tariffs hurt farmers")]
        diff = [_turn("a", "tariffs hurt farmers"), _turn("b", "quantum gravity puzzles")]
        self.assertAlmostEqual(bench.voice_similarity(same), 1.0)
        self.assertEqual(bench.voice_similarity(diff), 0.0)


class TestWorker(unittest.TestCase):

    def test_worker_writes_transcript(self):
        repo = str(Path(__file__).resolve().parent.parent)
        path = os.path.join(tempfile.mkdtemp(), "seed1.jsonl")
        args = argparse.Namespace(code_dir=repo, strategy="coverage", topic="Should cities ban cars?",
                                  transcript=path, length=6, seed=1)
        factory = _role_aware_factory()
        with patch("pandemonium.agents.base_agent.create_chat_model", side_effect=factory), \
             patch("pandemonium.agents.evaluator_agent.create_chat_model", side_effect=factory):
            bench.cmd_worker(args)
        self.assertEqual(len(bench.agent_turns(path)), 6)


if __name__ == "__main__":
    unittest.main()
