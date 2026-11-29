"""
Tests for room coverage: the territory ledger, the coverage strategy, diverse
casting, seeding, bounded summarizer and evaluator input, structured
evaluation, and follow-up seeding.

Like the other suites, these patch `create_chat_model` at both import sites,
so no API keys or network access are needed.
"""

import json
import os
import tempfile
import unittest
from unittest.mock import patch, MagicMock

from langchain_core.messages import AIMessage, HumanMessage

from pandemonium import ledger as territory
from pandemonium.agents.evaluator_agent import EvaluatorAgent, render
from pandemonium.agents.meta_agent import fill_diverse, _load_personas
from pandemonium.conversation import Conversation
from pandemonium.coverage_strategy import CoverageStrategy
from pandemonium.graph import _generate_summary, MAX_SUMMARY_MESSAGES
from pandemonium.transcript import TranscriptLogger

EVAL_JSON = {
    "highlights": ["a sharp exchange"],
    "claims": [{"claim": "X is cheap", "by": "a", "challenged_by": ["b"]}],
    "cruxes": ["whether X scales"],
    "unresolved": ["who pays"],
    "gaps": ["legal exposure"],
    "result": "X is worth a pilot.",
}


def _role_aware_factory(log=None):
    """Fake LLMs that answer like the keeper, the evaluator, or a chatter."""
    counter = {"n": 0}

    def factory(*args, **kwargs):
        def invoke(messages):
            counter["n"] += 1
            system = messages[0].content if messages else ""
            if log is not None:
                log.append(messages)
            if system.startswith(territory.KEEPER_PROMPT[:40]):
                content = json.dumps({"new": [f"point {counter['n']}"], "challenges": [], "supports": []})
            elif "Reply with JSON only" in system:
                content = json.dumps(EVAL_JSON)
            else:
                content = f"chat line {counter['n']}"
            response = AIMessage(content=content)
            response.usage_metadata = {"input_tokens": 10, "output_tokens": 5}
            return response

        llm = MagicMock()
        llm.invoke = invoke
        return llm

    return factory


class _Patched(unittest.TestCase):
    def setUp(self):
        self.calls = []
        factory = _role_aware_factory(self.calls)
        for target in ("pandemonium.agents.base_agent.create_chat_model",
                       "pandemonium.agents.evaluator_agent.create_chat_model"):
            p = patch(target, side_effect=factory)
            p.start()
            self.addCleanup(p.stop)


def _fake_llm(content):
    llm = MagicMock()
    response = AIMessage(content=content)
    response.usage_metadata = {"input_tokens": 1, "output_tokens": 1}
    llm.invoke = MagicMock(return_value=response)
    return llm


class TestLedger(unittest.TestCase):

    def test_fold_and_argued(self):
        events = [
            {"op": "raise", "id": "P1", "text": "a", "by": "x", "turn": 0},
            {"op": "challenge", "id": "P1", "by": "x", "turn": 1},  # self-challenge doesn't count
            {"op": "raise", "id": "P2", "text": "b", "by": "y", "turn": 1},
            {"op": "challenge", "id": "P2", "by": "z", "turn": 2},
        ]
        points = territory.fold(events)
        self.assertFalse(territory.is_argued(points["P1"]))
        self.assertTrue(territory.is_argued(points["P2"]))

    def test_update_parses_keeper_json(self):
        ledger = [{"op": "raise", "id": "P1", "text": "a", "by": "x", "turn": 0}]
        llm = _fake_llm('sure: {"new": ["n1", "n2", "n3"], "challenges": ["P1", "P9"], "supports": []}')
        events = territory.update(llm, ledger, "y", "msg", turn=1)
        raises = [e for e in events if e["op"] == "raise"]
        self.assertEqual([e["id"] for e in raises], ["P2", "P3"])  # capped at 2, ids continue
        self.assertEqual([e for e in events if e["op"] == "challenge"],
                         [{"op": "challenge", "id": "P1", "by": "y", "turn": 1}])  # unknown P9 dropped

    def test_update_tolerates_garbage(self):
        self.assertEqual(territory.update(_fake_llm("no json here"), [], "y", "m", 0), [])
        broken = MagicMock()
        broken.invoke.side_effect = RuntimeError("boom")
        self.assertEqual(territory.update(broken, [], "y", "m", 0), [])

    def test_keeper_input_is_bounded(self):
        ledger = [{"op": "raise", "id": f"P{i}", "text": f"t{i}", "by": "x", "turn": i} for i in range(1, 500)]
        llm = _fake_llm("{}")
        territory.update(llm, ledger, "y", "m", 600)
        prompt = llm.invoke.call_args[0][0][1].content
        self.assertEqual(prompt.count("unchallenged, by"), territory.MAX_POINTS_SHOWN)


META = {
    "skeptic": {"temperament": "cynic", "expertise": "legal", "trait": "devilsadvocate"},
    "wild": {"temperament": "chaos", "expertise": "designer", "trait": "chaos"},
    "plain": {"temperament": "bland", "expertise": "engineer", "trait": "detached"},
}


class TestCoverageStrategy(unittest.TestCase):

    def setUp(self):
        self.strategy = CoverageStrategy(noise_scale=0.0)

    def _pick(self, ledger, history, count):
        return self.strategy.select_next_speaker(list(META), None, [], history, META, count, 30, ledger=ledger)

    def test_unchallenged_point_goes_to_challenger(self):
        ledger = [{"op": "raise", "id": "P1", "text": "rules are fine", "by": "plain", "turn": 0}]
        self.assertEqual(self._pick(ledger, ["plain"], 1), "skeptic")
        focus = self.strategy.focus_for("skeptic", ledger, META, 1)
        self.assertIn("@plain", focus)
        self.assertIn("rules are fine", focus)

    def test_raiser_is_never_pointed_at_own_point(self):
        ledger = [{"op": "raise", "id": "P1", "text": "mine", "by": "skeptic", "turn": 5}]
        self.assertIsNone(self.strategy.focus_for("skeptic", ledger, META, 6))

    def test_stagnant_room_goes_to_novelty(self):
        ledger = [
            {"op": "raise", "id": "P1", "text": "old", "by": "skeptic", "turn": 0},
            {"op": "challenge", "id": "P1", "by": "plain", "turn": 1},
        ]
        history = ["skeptic", "plain", "skeptic", "plain", "skeptic", "plain"]
        self.assertEqual(self._pick(ledger, history, 6), "wild")
        self.assertIn("nobody has said yet", self.strategy.focus_for("wild", ledger, META, 6))

    def test_focus_is_one_line(self):
        ledger = [{"op": "raise", "id": "P1", "text": "x", "by": "plain", "turn": 0}]
        self.assertNotIn("\n", self.strategy.focus_for("wild", ledger, META, 1))


class TestDiverseCasting(unittest.TestCase):

    def test_blank_cast_is_distinct_on_every_axis(self):
        personas = _load_personas()
        alias = {k: v for k, v in personas["traits"].items()}
        for _ in range(50):
            cast = fill_diverse([(None, None, None)] * 5)
            self.assertEqual(len({c[0] for c in cast}), 5)
            self.assertEqual(len({c[1] for c in cast}), 5)
            self.assertEqual(len({alias[c[2]] for c in cast}), 5)  # aliases count once

    def test_explicit_fields_kept_and_avoided(self):
        cast = fill_diverse([("cynic", "legal", "chaos"), (None, None, None)])
        self.assertEqual(cast[0], ("cynic", "legal", "chaos"))
        self.assertNotIn(cast[1][0], {"cynic"})
        self.assertNotIn(cast[1][1], {"legal"})
        self.assertNotIn(cast[1][2], {"chaos"})

    def test_larger_cast_than_axis_still_fills(self):
        cast = fill_diverse([(None, None, None)] * 30)
        self.assertTrue(all(all(c) for c in cast))


class TestSeeding(_Patched):

    def test_same_seed_same_room(self):
        a = Conversation(topic="t", seed=7)
        b = Conversation(topic="t", seed=7)
        self.assertEqual(list(a.agent_registry), list(b.agent_registry))


class TestBoundedInputs(unittest.TestCase):

    def test_summary_reads_only_new_messages(self):
        messages = [HumanMessage(content=f"m{i}") for i in range(300)]
        broker = MagicMock()
        broker.llm = _fake_llm("recap")
        state = {"messages": messages, "summary": "old recap", "summarized_upto": 290}
        update = _generate_summary(state, broker)
        prompt = broker.llm.invoke.call_args[0][0][1].content
        self.assertIn("old recap", prompt)
        self.assertNotIn("m289\n", prompt + "\n")
        self.assertIn("m290", prompt)
        self.assertEqual(update, {"summary": "recap", "summarized_upto": 300})

    def test_summary_caps_backlog(self):
        messages = [HumanMessage(content=f"m{i}") for i in range(300)]
        broker = MagicMock()
        broker.llm = _fake_llm("recap")
        _generate_summary({"messages": messages, "summary": "", "summarized_upto": 0}, broker)
        prompt = broker.llm.invoke.call_args[0][0][1].content
        self.assertEqual(len(prompt.splitlines()), MAX_SUMMARY_MESSAGES)

    @patch("pandemonium.agents.evaluator_agent.create_chat_model")
    def test_evaluator_chunks_and_carries_notes(self, mock_create):
        mock_create.return_value = _fake_llm(json.dumps(EVAL_JSON))
        evaluator = EvaluatorAgent("judge")
        result = evaluator.evaluate([f"line {i}" for i in range(100)], chunk_size=40)
        calls = mock_create.return_value.invoke.call_args_list
        self.assertEqual(len(calls), 3)
        for call in calls:
            body = call[0][0][1].content
            self.assertLessEqual(sum(1 for l in body.splitlines() if l.startswith("line ")), 40)
        self.assertIn("Your notes from the earlier parts", calls[1][0][0][1].content)
        self.assertEqual(result["evaluation"]["result"], "X is worth a pilot.")
        self.assertIn("Result: X is worth a pilot.", result["content"])
        self.assertIn("Never raised:\n- legal exposure", result["content"])

    @patch("pandemonium.agents.evaluator_agent.create_chat_model")
    def test_evaluator_prose_fallback(self, mock_create):
        mock_create.return_value = _fake_llm("just prose. Result: fine.")
        result = EvaluatorAgent("judge").evaluate(["a", "b"])
        self.assertIsNone(result["evaluation"])
        self.assertEqual(result["content"], "just prose. Result: fine.")


class TestCoverageRunE2E(_Patched):

    def _run(self, **kwargs):
        path = os.path.join(tempfile.mkdtemp(), "t.jsonl")
        logger = TranscriptLogger(path)
        conv = Conversation(topic="Should cities ban cars?", strategy_name="coverage",
                            transcript_logger=logger, seed=3, **kwargs)
        conv.set_max_messages(8)
        events = list(conv.run())
        logger.close()
        with open(path) as f:
            entries = [json.loads(l) for l in f]
        return conv, events, entries

    def test_full_run_keeps_ledger_and_focus(self):
        conv, events, entries = self._run()
        agent_turns = [e for e in entries if e["speaker_type"] == "agent"]
        self.assertEqual(len(agent_turns), 8)
        self.assertTrue(any(e["focus"] for e in agent_turns[1:]), "strategy never steered a speaker")
        for e in agent_turns:
            if e["focus"]:
                self.assertNotIn("\n", e["focus"])
        self.assertEqual(events[-1]["type"], "complete")
        self.assertEqual(events[-1]["evaluation"]["result"], "X is worth a pilot.")
        evaluator_entry = [e for e in entries if e["speaker_type"] == "evaluator"][0]
        self.assertEqual(evaluator_entry["evaluation"]["gaps"], ["legal exposure"])

    def test_focus_reaches_speaker_but_not_state(self):
        conv, events, entries = self._run()
        steered = [m for m in self.calls if "BrokerBobby to @" in m[-2].content]
        self.assertTrue(steered)
        self.assertFalse(any("BrokerBobby to @" in e["content"] for e in events))

    def test_prior_seeds_introduction(self):
        conv, events, _ = self._run(prior=EVAL_JSON)
        intro = events[0]["content"]
        self.assertIn("whether X scales", intro)
        self.assertIn("legal exposure", intro)
        self.assertIn("X is worth a pilot.", intro)

    def test_non_coverage_strategies_keep_no_ledger(self):
        conv = Conversation(topic="t", strategy_name="round_robin", seed=1)
        conv.set_max_rounds(1)
        list(conv.run())
        keeper_calls = [m for m in self.calls if m[0].content.startswith(territory.KEEPER_PROMPT[:40])]
        self.assertEqual(keeper_calls, [])


class TestFollowUpLoading(unittest.TestCase):

    def test_reads_evaluation_from_jsonl(self):
        import main
        path = os.path.join(tempfile.mkdtemp(), "run.jsonl")
        with open(path, "w") as f:
            f.write(json.dumps({"type": "message", "content": "hi"}) + "\n")
            f.write(json.dumps({"type": "complete", "content": "...", "evaluation": EVAL_JSON}) + "\n")
        self.assertEqual(main._load_prior(path), EVAL_JSON)

    def test_reads_bare_evaluation_json(self):
        import main
        path = os.path.join(tempfile.mkdtemp(), "eval.json")
        with open(path, "w") as f:
            json.dump(EVAL_JSON, f, indent=2)
        self.assertEqual(main._load_prior(path), EVAL_JSON)

    def test_missing_evaluation_is_config_error(self):
        import main
        path = os.path.join(tempfile.mkdtemp(), "run.jsonl")
        with open(path, "w") as f:
            f.write('{"type": "message"}\n{"type": "message"}\n')
        with self.assertRaises(ValueError):
            main._load_prior(path)


if __name__ == "__main__":
    unittest.main()
