"""Offline phase 19 tests. No API keys, microphone or installed model needed."""
import asyncio
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.core.turn_assembler import TurnAssembler, looks_incomplete
from app.core.latency_tracker import TurnTiming
from app.core.session_profile import build_question_input


def timing(text, *, final=None, nova=None):
    now = time.perf_counter() if final is None else final
    return TurnTiming(now - .1, now, now, "nova_final" if nova else "flux",
                      "portaudio_adc", 1.0, text, nova)


class ClassificationTests(unittest.TestCase):
    def test_obvious_fragments(self):
        for text in ("Okay. How many times", "What is the", "Can you explain me",
                     "What is the difference between", "Can you write code for"):
            with self.subTest(text=text):
                self.assertTrue(looks_incomplete(text))

    def test_complete_questions_are_not_held(self):
        for text in ("What is RAG?", "What is Redis used for?", "Explain decorators.",
                     "Can you give me an example?", "What are stacks in Python?",
                     "How do you handle disagreements?", "Okay.", "Yes.",
                     "Can you explain with sets in Python?"):
            with self.subTest(text=text):
                self.assertFalse(looks_incomplete(text))


class TurnTests(unittest.IsolatedAsyncioTestCase):
    def make_gate(self, soft=.03, hard=.13):
        self.submitted = []
        self.events = []
        gate = TurnAssembler(lambda text, t: self.submitted.append((text, t)) or True,
                             on_event=self.events.append, soft_wait=soft, hard_wait=hard)
        self.addCleanup(gate.close)
        return gate

    async def test_complete_question_submitted_synchronously(self):
        g = self.make_gate()
        t = timing("What is RAG?")
        self.assertTrue(g.accept("What is RAG?", t))
        self.assertEqual(self.submitted, [("What is RAG?", t)])
        self.assertEqual(g.held_count, 0)

    async def test_split_question_joined_once(self):
        g = self.make_gate()
        first = timing("Okay. How many times", nova="Okay. How many times?")
        second = timing("does the system retry a failed read?", nova="does the system retrieve a failed read?")
        g.accept("Okay. How many times", first)
        self.assertEqual(self.submitted, [])
        g.accept("does the system retry a failed read?", second)
        self.assertEqual(len(self.submitted), 1)
        text, combined = self.submitted[0]
        self.assertEqual(text, "Okay. How many times does the system retry a failed read?")
        self.assertEqual(combined.speech_end_at, second.speech_end_at)
        self.assertEqual(combined.flux_final_at, second.flux_final_at)
        self.assertEqual(combined.alignment_source, "merged")
        self.assertIn("retrieve a failed read", combined.nova_transcript)
        self.assertIn("speech_recognition_alternatives", build_question_input(text, combined))
        await asyncio.sleep(.04)
        self.assertEqual(len(self.submitted), 1)

    async def test_pause_then_continuation_extends_only_pending(self):
        g = self.make_gate(soft=.025, hard=.20)
        t = timing("Can you explain me")
        g.accept("Can you explain me", t)
        g.note_event({"type":"live", "stage":"speaking", "received_at":t.flux_final_at + .001})
        await asyncio.sleep(.055)
        self.assertFalse(self.submitted)
        g.accept("that in simple terms?", timing("that in simple terms?"))
        self.assertEqual(self.submitted[0][0], "Can you explain me that in simple terms?")
        self.assertEqual(g.merged_count, 1)

    async def test_activity_before_alignment_completes(self):
        g = self.make_gate(soft=.025, hard=.2)
        t = timing("How many times")
        # The next audio has already started by the time alignment resolves.
        g.note_event({"type":"live", "stage":"speaking", "received_at":t.flux_final_at + .001})
        g.accept("How many times", t)
        await asyncio.sleep(.055)
        self.assertFalse(self.submitted)
        g.accept("does it retry?", timing("does it retry?"))
        self.assertEqual(self.submitted[0][0], "How many times does it retry?")

    async def test_previous_activity_does_not_extend_timeout(self):
        g = self.make_gate(soft=.025, hard=.2)
        t = timing("What is the")
        g.note_event({"type":"live", "stage":"speaking", "received_at":t.flux_final_at - .05})
        g.accept("What is the", t)
        await asyncio.sleep(.06)
        self.assertEqual(self.submitted, [("What is the", t)])
        self.assertEqual(g.timeout_count, 1)

    async def test_hard_timeout_despite_repeated_activity(self):
        g = self.make_gate(soft=.02, hard=.08)
        t = timing("How many times")
        g.accept("How many times", t)
        for _ in range(3):
            g.note_event({"type":"live", "stage":"speaking", "received_at":time.perf_counter()})
            await asyncio.sleep(.012)
        await asyncio.sleep(.08)
        self.assertEqual(len(self.submitted), 1)
        self.assertEqual(g.timeout_count, 1)

    async def test_independent_question_not_merged(self):
        g = self.make_gate()
        g.accept("What is the", timing("What is the"))
        g.accept("Explain decorators in Python.", timing("Explain decorators in Python."))
        self.assertEqual([x[0] for x in self.submitted], ["What is the", "Explain decorators in Python."])

    async def test_request_intro_and_wh_clause(self):
        g = self.make_gate()
        g.accept("Can you explain me", timing("Can you explain me"))
        g.accept("what is RAG?", timing("what is RAG?"))
        self.assertEqual(self.submitted[0][0], "Can you explain me what is RAG?")
        self.assertEqual(len(self.submitted), 1)

    async def test_acknowledgment_not_appended(self):
        g = self.make_gate()
        g.accept("How many times", timing("How many times"))
        g.accept("Okay.", timing("Okay."))
        self.assertEqual([x[0] for x in self.submitted], ["How many times", "Okay."])

    async def test_manual_flush_preserves_order_without_duplicate(self):
        g = self.make_gate()
        g.accept("Can you explain me", timing("Can you explain me"))
        g.flush()
        g.accept("Explain Python.", timing("Explain Python."))
        await asyncio.sleep(.04)
        self.assertEqual(len(self.submitted), 2)

    async def test_stop_cancels_pending(self):
        g = self.make_gate()
        g.accept("How many times", timing("How many times"))
        g.close()
        await asyncio.sleep(.06)
        self.assertEqual(self.submitted, [])
        self.assertFalse(g.accept("does it retry?", None))

    async def test_multiple_fragments_bounded(self):
        g = self.make_gate()
        g.accept("What is the", timing("What is the"))
        g.accept("difference between", timing("difference between"))
        g.accept("Python and", timing("Python and"))
        self.assertEqual(len(self.submitted), 1)
        self.assertEqual(g.merged_count, 2)


class BridgeIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_live_session_merges_and_clears_pending(self):
        from app.core.live_session import LiveSession
        submitted = []

        class FakeAudio:
            def stop(self):
                pass

        class FakeOrchestrator:
            def __init__(self, on_event):
                self.latency = SimpleNamespace(summary=lambda: {})
            async def start(self):
                pass
            async def stop(self):
                pass
            def submit_turn(self, text, t):
                submitted.append((text, t))
                return True

        class FakeSpeech:
            def __init__(self, audio_capture, on_timed_transcript, on_event):
                self.accept = on_timed_transcript
                self.event = on_event
            async def run(self):
                first = timing("How many times")
                self.event({"type":"listening"})
                self.accept("How many times", first)
                self.event({"type":"live", "stage":"speaking",
                            "received_at":first.flux_final_at + .001})
                self.accept("does it retry?", timing("does it retry?"))

        from app.core import live_session
        session = LiveSession()
        with (
            patch.object(live_session, "AudioCapture", FakeAudio),
            patch.object(live_session, "Orchestrator", FakeOrchestrator),
            patch.object(live_session, "SpeechToText", FakeSpeech),
        ):
            await session._run()
        self.assertEqual(len(submitted), 1)
        self.assertEqual(submitted[0][0], "How many times does it retry?")
        snapshot = session.snapshot(heartbeat=False)
        self.assertEqual(snapshot["pending_transcript"], "")
        self.assertEqual(snapshot["summary"]["merged_fragments"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
