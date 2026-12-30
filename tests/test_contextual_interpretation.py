"""Offline safety, compatibility, and matching tests. No audio or API keys."""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from app.core.contextual_interpretation import ContextualInterpreter, INTERPRETATION_INSTRUCTIONS
from app.core.session_profile import build_question_input
from app.core.llm_service import LLMService
from app.runtime_settings import load_settings
from tests.benchmark_transcription import distance, evaluate


def timing(a, b):
    return SimpleNamespace(flux_transcript=a, nova_transcript=b, alignment_source="nova_final")


def envelope(a, b):
    return build_question_input(b, timing(a, b))


class InterpretationTests(unittest.TestCase):
    def test_unseen_entity_and_both_hypotheses(self):
        matcher = ContextualInterpreter(["VexaFlow"])
        result, candidates = matcher.enrich(envelope("what is vexa floe", "what is vexer flow"))
        self.assertEqual([c.term for c in candidates], ["VexaFlow"])
        obj = json.loads(result)
        self.assertEqual(obj["selected_transcript"], "what is vexer flow")
        self.assertEqual(obj["flux_transcript"], "what is vexa floe")
        self.assertEqual(obj["nova_transcript"], "what is vexer flow")
        self.assertEqual(obj["contextual_candidates"][0]["term"], "VexaFlow")
        self.assertNotIn("score", obj["contextual_candidates"][0])

    def test_cross_domain_not_fixed_dictionary(self):
        for term, a, b in (
            ("enthalpy balance", "describe enthalpee balance", "describe entalpy balance"),
            ("modal analysis", "what is model analisis", "what is modle analysis"),
            ("LangGraph", "what is land graf", "what is lang graf"),
        ):
            with self.subTest(term=term):
                hints = ContextualInterpreter([term]).candidates(a, b)
                self.assertTrue(hints)
                self.assertEqual(hints[0].term, term)

    def test_no_context_no_match(self):
        q = envelope("land graf", "lang graf")
        self.assertEqual(ContextualInterpreter().enrich(q), (q, ()))

    def test_agreement_no_replacement(self):
        self.assertEqual(ContextualInterpreter(["LangGraph"]).candidates("land graph", "land graph"), ())
        self.assertEqual(ContextualInterpreter(["LangGraph"]).candidates("land graph", "Land graph?"), ())

    def test_exact_alternate_already_available(self):
        self.assertEqual(ContextualInterpreter(["LangGraph"]).candidates("land graf", "LangGraph"), ())

    def test_one_provider_missing(self):
        self.assertEqual(ContextualInterpreter(["VexaFlow"]).candidates("vexa floe", None), ())

    def test_unrelated_literal_and_short_acronym(self):
        matcher = ContextualInterpreter(["VexaFlow", "RAG", "Redis"])
        self.assertEqual(matcher.candidates("how does revenue grow", "what is revenue growth"), ())
        self.assertEqual(matcher.candidates("what is rug", "what is drag"), ())

    def test_numbers_never_inferred(self):
        self.assertEqual(ContextualInterpreter(["Model 123"]).candidates("explain model 124", "explain modle 125"), ())

    def test_severe_ambiguity_not_forced(self):
        self.assertEqual(ContextualInterpreter(["spiral traversal"]).candidates("spiral dorsal", "spironolazone"), ())

    def test_bounds_and_disabled(self):
        self.assertEqual(ContextualInterpreter(["VexaFlow"], budget_ms=0).candidates("vexa floe", "vexer flow"), ())
        self.assertEqual(ContextualInterpreter(["VexaFlow"]).candidates("long " * 500, "vexa floe"), ())
        self.assertEqual(ContextualInterpreter(["VexaFlow"]).candidates("and " * 45 + "vexa floe", "vexer flow"), ())

    def test_disabled_config(self):
        cfg = load_settings({"CA_CONTEXTUAL_HINTS_ENABLED": "0", "CA_CONTEXTUAL_HINT_BUDGET_MS": "0"})
        self.assertEqual(cfg.contextual_hints_enabled, 0)
        self.assertEqual(cfg.contextual_hint_budget_ms, 0)

    def test_prompt_instruction_only_with_hints(self):
        llm = LLMService.__new__(LLMService)
        llm.system_prompt = "Base prompt"
        q, _ = ContextualInterpreter(["VexaFlow"]).enrich(envelope("vexa floe", "vexer flow"))
        self.assertIn(INTERPRETATION_INSTRUCTIONS, llm.build_messages(q)[0]["content"])
        self.assertEqual(llm.build_messages("Typed question")[0]["content"], "Base prompt")
        self.assertEqual(llm.build_messages(q)[-1]["content"], q)

    def test_retrieval_ignores_candidate(self):
        from app.core.knowledge_index import make_queries
        q = envelope("vexa floe", "vexer flow")
        enriched, _ = ContextualInterpreter(["VexaFlow"]).enrich(q)
        self.assertEqual(make_queries(q), make_queries(enriched))


class IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_current_request_only_raw_history(self):
        from app.core.orchestrator import Orchestrator
        from app.core.latency_tracker import TurnTiming
        import time
        now = time.perf_counter()
        ts = TurnTiming(now - .1, now, now, "nova_final", "portaudio_adc", .5,
                        "what is vexa floe", "what is vexer flow")
        llm = MagicMock(last_finish_reason="stop", last_first_content_time=0., last_total_time=0.)
        llm.generate_response = AsyncMock(return_value="Could you confirm you mean VexaFlow?")
        llm.close = AsyncMock()
        detector = MagicMock()
        detector.evaluate.return_value = SimpleNamespace(should_process=True, text="what is vexer flow")
        detector.is_skip_response.return_value = False
        context = MagicMock()
        context.get_history.return_value = []
        context.get_statistics.return_value = {}
        events = []
        with (patch("app.core.orchestrator.LLMService", return_value=llm),
              patch("app.core.orchestrator.QuestionDetector", return_value=detector),
              patch("app.core.orchestrator.ContextManager", return_value=context)):
            orch = Orchestrator(on_event=events.append)
        orch.set_recognition_terms(["VexaFlow"])
        await orch.start()
        try:
            orch.submit_turn("what is vexer flow", ts)
            await asyncio.wait_for(orch.turn_queue.join(), 1)
            self.assertEqual(llm.generate_response.await_count, 1)
            sent = json.loads(llm.generate_response.await_args.kwargs["question"])
            saved = json.loads(context.add_turn.call_args.args[0])
            self.assertEqual(sent["contextual_candidates"][0]["term"], "VexaFlow")
            self.assertNotIn("contextual_candidates", saved)
            self.assertEqual(saved["selected_transcript"], "what is vexer flow")
            self.assertTrue(any(e["type"] == "turn_interpretation" for e in events))
        finally:
            await orch.stop()

    async def test_live_session_receives_reviewed_terms(self):
        from app.core.live_session import LiveSession
        seen = []
        class Audio:
            def stop(self): pass
        class FakeOrch:
            def __init__(self, on_event):
                self.latency = SimpleNamespace(summary=lambda: {})
            def set_recognition_terms(self, terms):
                seen.append(("interpretation", terms))
            def submit_turn(self, text, timing=None): return True
            async def start(self): pass
            async def stop(self): pass
        class Speech:
            def __init__(self, audio_capture, on_timed_transcript, on_event, keyterms):
                seen.append(("stt", keyterms))
            async def run(self): pass
        session = LiveSession()
        session._keyterms = ("VexaFlow",)
        with (patch("app.core.live_session.AudioCapture", Audio),
              patch("app.core.live_session.Orchestrator", FakeOrch),
              patch("app.core.live_session.SpeechToText", Speech)):
            await session._run()
        self.assertEqual(seen, [("interpretation", ("VexaFlow",)), ("stt", ("VexaFlow",))])

    async def test_snapshot_candidate_isolation(self):
        from app.core.live_session import LiveSession
        session = LiveSession()
        session._event({"type": "turn_queued", "turn_id": 1, "transcript": "original"})
        session._event({"type": "turn_interpretation", "turn_id": 1,
                        "candidates": [{"term": "VexaFlow"}], "elapsed_ms": .4})
        snapshot = session.snapshot(heartbeat=False)
        snapshot["turns"][0]["contextual_candidates"][0]["term"] = "changed"
        self.assertEqual(session.snapshot(heartbeat=False)["turns"][0]["contextual_candidates"][0]["term"], "VexaFlow")
        self.assertEqual(snapshot["turns"][0]["transcript"], "original")

    async def test_disabled_matcher_no_enrichment(self):
        from app.core.orchestrator import Orchestrator
        from app.runtime_settings import RuntimeSettings
        from dataclasses import replace
        orch = Orchestrator.__new__(Orchestrator)
        with patch("app.core.orchestrator.SETTINGS", replace(RuntimeSettings(), contextual_hints_enabled=0)):
            orch.set_recognition_terms(["VexaFlow"])
        q = envelope("vexa floe", "vexer flow")
        self.assertEqual(orch.contextual_interpreter.enrich(q), (q, ()))


class BenchmarkTests(unittest.TestCase):
    def test_word_errors(self):
        self.assertEqual(distance(("one", "two"), ("one", "three")), 1)
        self.assertEqual(distance(("one", "two"), ()), 2)
        self.assertEqual(distance(("one",), ("one", "two")), 1)

    def test_missing_provider_and_missing_selected(self):
        n, s, _ = evaluate([{"reference": "VexaFlow works", "flux": "VexaFlow works",
                             "nova": "", "selected": "", "expected_terms": "VexaFlow"}])
        self.assertEqual(n, 1)
        self.assertEqual(s["nova"]["rows"], 0)
        self.assertEqual(s["selected"]["edits"], 2)
        self.assertEqual(s["flux"]["term_hits"], 1)

    def test_hint_eval_not_transcript_correction(self):
        rows = [{"reference": "VexaFlow works", "flux": "vexa floe works",
                 "nova": "vexer flow works", "selected": "vexer flow works", "expected_terms": "VexaFlow"}]
        _, before, _ = evaluate(rows)
        _, after, hints = evaluate(rows, ContextualInterpreter(["VexaFlow"]))
        self.assertEqual(before, after)
        self.assertEqual(hints["in_reference"], 1)

    def test_reference_required(self):
        with self.assertRaises(ValueError):
            evaluate([{"reference": ""}])


if __name__ == "__main__":
    unittest.main(verbosity=2)
