import asyncio
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from types import SimpleNamespace

from app.core.live_session import LiveSession
from app.core.orchestrator import Orchestrator


def wait_until(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError("Timed out waiting for worker")


class FakeAudio:
    def stop(self):
        pass


class FakeOrchestrator:
    def __init__(self, on_event=None):
        self.on_event = on_event
        self.latency = SimpleNamespace(summary=lambda: {})
        self.turn_id = 0

    async def start(self):
        pass

    async def stop(self):
        pass

    def submit_turn(self, text, timing=None):
        self.turn_id += 1
        n = self.turn_id
        self.on_event({"type": "turn_queued", "turn_id": n, "transcript": text,
                       "source": "typed" if timing is None else "nova_final"})
        self.on_event({"type": "turn_processing", "turn_id": n, "transcript": text})
        self.on_event({"type": "turn_result", "turn_id": n, "outcome": "answered",
                       "response": "Mock answer", "latency_ms": 1500})
        return True


class FakeSpeech:
    def __init__(self, audio_capture, on_timed_transcript, on_event):
        self.on_event = on_event
        self.submit = on_timed_transcript
    async def run(self):
        self.on_event({"type": "nova_status", "available": True})
        self.on_event({"type": "listening"})
        self.on_event({"type": "live", "transcript": "Question", "stage": "speaking"})
        await asyncio.Event().wait()


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.patchers = [
            patch("app.core.live_session.AudioCapture", FakeAudio),
            patch("app.core.live_session.Orchestrator", FakeOrchestrator),
            patch("app.core.live_session.SpeechToText", FakeSpeech),
        ]
        for p in self.patchers:
            p.start()
        self.sessions = []

    def tearDown(self):
        for s in self.sessions:
            s.stop()
            if s._thread is not None:
                s._thread.join(3)
        for p in self.patchers:
            p.stop()

    def make(self, **kwargs):
        s = LiveSession(**kwargs)
        self.sessions.append(s)
        return s

    def test_start_stop_and_typed_question(self):
        s = self.make()
        self.assertTrue(s.start())
        wait_until(lambda: s.snapshot()["status"] == "listening")
        self.assertEqual(s.snapshot()["live"], "Question")
        self.assertTrue(s.submit_text("What is RAG?"))
        wait_until(lambda: len(s.snapshot()["turns"]) == 1)
        wait_until(lambda: s.snapshot()["turns"][0]["outcome"] == "answered")
        self.assertEqual(s.snapshot()["turns"][0]["response"], "Mock answer")
        self.assertTrue(s.stop())
        wait_until(lambda: s.snapshot()["status"] == "stopped")

    def test_only_one_microphone_session(self):
        first, second = self.make(), self.make()
        self.assertTrue(first.start())
        wait_until(lambda: first.snapshot()["status"] == "listening")
        self.assertFalse(second.start())
        self.assertTrue(first.stop())
        first._thread.join(3)
        self.assertTrue(second.start())

    def test_browser_heartbeat_timeout(self):
        s = self.make(heartbeat_timeout=.24)
        self.assertTrue(s.start())
        wait_until(lambda: s.snapshot(heartbeat=False)["status"] == "stopped")
        self.assertIn("browser", s.snapshot()["notice"])

    def test_startup_failure_releases_lock(self):
        s = self.make()
        with patch("app.core.live_session.AudioCapture", side_effect=RuntimeError("mock")):
            self.assertTrue(s.start())
            s._thread.join(3)
        self.assertEqual(s.snapshot()["status"], "error")
        another = self.make()
        self.assertTrue(another.start())


class ObserverTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_orchestrator_emits_answer(self):
        observed = []
        llm = MagicMock(last_finish_reason="stop", last_first_content_time=0.,
                        last_total_time=0.)
        llm.generate_response = AsyncMock(return_value="Test answer")
        llm.close = AsyncMock()
        detector = MagicMock()
        detector.evaluate.return_value = SimpleNamespace(should_process=True, text="Question")
        detector.is_skip_response.return_value = False
        context = MagicMock()
        context.get_history.return_value = []
        context.get_statistics.return_value = {}
        with (
            patch("app.core.orchestrator.LLMService", return_value=llm),
            patch("app.core.orchestrator.QuestionDetector", return_value=detector),
            patch("app.core.orchestrator.ContextManager", return_value=context),
        ):
            orch = Orchestrator(on_event=observed.append)
        await orch.start()
        try:
            self.assertTrue(orch.submit_turn("Question"))
            await asyncio.wait_for(orch.turn_queue.join(), 1)
            self.assertEqual([e["type"] for e in observed],
                             ["turn_queued", "turn_processing", "turn_result"])
            self.assertEqual(observed[-1]["response"], "Test answer")
        finally:
            await orch.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
