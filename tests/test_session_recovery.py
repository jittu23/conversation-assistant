"""Offline failure-injection checks. No microphone, API keys or network used."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace
from contextlib import asynccontextmanager
import unittest
from unittest.mock import patch, AsyncMock

from app.core import live_session, speech_to_text
from app.core.live_session import LiveSession
from app.core.speech_recovery import (
    RecoverableSpeechError, RecoveryPolicy, SpeechRecovery,
    SpeechRecoveryExhausted, transport_failure,
)
from app.runtime_settings import SETTINGS, load_settings
from websockets.exceptions import InvalidStatus


class PolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_transient_recovery(self):
        events = []
        waits = []
        async def sleep(delay):
            waits.append(delay)
        recovery = SpeechRecovery(RecoveryPolicy(), on_event=events.append, sleep=sleep)
        async def epoch():
            recovery.connected()
            if recovery.epochs == 1:
                raise RecoverableSpeechError("connection_closed")
        await recovery.run(epoch, lambda: False)
        self.assertEqual(waits, [.5])
        self.assertEqual([e["type"] for e in events], ["speech_reconnecting", "speech_recovered"])
        self.assertEqual(recovery.summary()["recovered_connections"], 1)
        self.assertEqual(recovery.summary()["speech_epochs"], 2)

    async def test_exhausted(self):
        waits = []
        async def sleep(delay):
            waits.append(delay)
        recovery = SpeechRecovery(RecoveryPolicy(max_consecutive=3), sleep=sleep)
        async def epoch():
            raise RecoverableSpeechError("network_unavailable")
        with self.assertRaises(SpeechRecoveryExhausted):
            await recovery.run(epoch, lambda: False)
        self.assertEqual(waits, [.5, 1., 2.])
        self.assertEqual(recovery.epochs, 4)

    async def test_stable_session_still_obeys_total_limit(self):
        now = [0.]
        async def sleep(delay):
            now[0] += delay
        recovery = SpeechRecovery(RecoveryPolicy(max_consecutive=1, max_total=2),
                                  clock=lambda: now[0], sleep=sleep)
        async def epoch():
            recovery.connected()
            now[0] += 61.
            raise RecoverableSpeechError("network_unavailable")
        with self.assertRaises(SpeechRecoveryExhausted):
            await recovery.run(epoch, lambda: False)
        self.assertEqual(recovery.reconnects, 2)
        self.assertEqual(recovery.recoveries, 2)

    async def test_fatal_errors_not_retried(self):
        recovery = SpeechRecovery(RecoveryPolicy())
        async def epoch():
            raise ValueError("invalid configuration")
        with self.assertRaises(ValueError):
            await recovery.run(epoch, lambda: False)
        self.assertEqual(recovery.reconnects, 0)
        for status in (400, 401, 402, 403, 429):
            self.assertIsNone(transport_failure(InvalidStatus(SimpleNamespace(status_code=status))))
        self.assertEqual(transport_failure(InvalidStatus(SimpleNamespace(status_code=503))),
                         "provider_busy")

    async def test_cancel_backoff(self):
        sleeping = asyncio.Event()
        async def sleep(delay):
            sleeping.set()
            await asyncio.Event().wait()
        recovery = SpeechRecovery(RecoveryPolicy(), sleep=sleep)
        async def epoch():
            raise RecoverableSpeechError("connection_closed")
        task = asyncio.create_task(recovery.run(epoch, lambda: False))
        await asyncio.wait_for(sleeping.wait(), .5)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(recovery.epochs, 1)

    def test_settings(self):
        self.assertEqual(load_settings({}).speech_reconnect_attempts, 4)
        with self.assertRaises(ValueError):
            load_settings({"CA_SPEECH_RECONNECT_ATTEMPTS": "5", "CA_SPEECH_RECONNECT_TOTAL": "3"})


class AudioFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_stalled_read(self):
        class Audio:
            def read(self, timeout):
                return None
        speech = speech_to_text.SpeechToText(Audio())
        with patch.object(speech_to_text, "SETTINGS", replace(SETTINGS, audio_stall_ms=0)):
            with self.assertRaisesRegex(RecoverableSpeechError, "audio_stalled"):
                await speech.send_audio(None)

    async def test_primary_normal_eof_releases_audio_and_retries(self):
        lifecycle = []
        class Audio:
            def start(self):
                lifecycle.append("start")
            def stop(self):
                lifecycle.append("stop")
        class Socket:
            async def close(self):
                lifecycle.append("close_nova")
        speech = speech_to_text.SpeechToText(Audio())
        @asynccontextmanager
        async def primary(headers):
            try:
                yield object()
            finally:
                lifecycle.append("close_flux")
        async def eof(ws):
            return
        async def forever(ws):
            await asyncio.Event().wait()
        with (
            patch.object(speech_to_text.Config, "DEEPGRAM_API_KEY", "mock", create=True),
            patch.object(speech, "_primary_socket", primary),
            patch.object(speech, "_open_socket", AsyncMock(return_value=Socket())),
            patch.object(speech, "_run_nova", forever),
            patch.object(speech, "send_audio", forever),
            patch.object(speech, "receive_transcription", eof),
        ):
            with self.assertRaisesRegex(RecoverableSpeechError, "primary_stream_ended"):
                await speech.run()
        self.assertEqual(lifecycle, ["start", "stop", "close_nova", "close_flux"])

    async def test_classifies_network_failure(self):
        speech = speech_to_text.SpeechToText(None)
        async def lost():
            raise ConnectionResetError("mock")
        with patch.object(speech, "_run_epoch", lost):
            with self.assertRaisesRegex(RecoverableSpeechError, "network_unavailable"):
                await speech.run()


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_epoch_recovery_preserves_orchestrator_and_ui_bounds(self):
        session = LiveSession(history_limit=50)
        audio_instances = []
        orch_instances = []
        epochs = []
        class Audio:
            def __init__(self):
                self.closed = False
                audio_instances.append(self)
            def stop(self):
                self.closed = True
        class Orch:
            def __init__(self, on_event):
                self.event = on_event
                self.turn_id = 0
                self.latency = SimpleNamespace(summary=lambda: {})
                orch_instances.append(self)
            async def start(self): pass
            async def stop(self): pass
            def submit_turn(self, text, timing=None):
                self.turn_id += 1
                self.event({"type":"turn_queued", "turn_id":self.turn_id, "transcript":text})
                self.event({"type":"turn_result", "turn_id":self.turn_id,
                            "outcome":"answered", "response":"mock"})
                return True
        class Speech:
            def __init__(self, audio_capture, on_timed_transcript, on_event):
                self.event = on_event
                epochs.append(self)
                if len(epochs) == 2:
                    assert audio_instances[0].closed
            async def run(self):
                self.event({"type":"listening"})
                if len(epochs) == 1:
                    for i in range(60):
                        session._submit_on_loop(f"Question {i}?")
                    self.event({"type":"turn_pending", "transcript":"unfinished"})
                    raise RecoverableSpeechError("connection_closed")
                assert session.snapshot()["pending_transcript"] == ""
                for i in range(60, 120):
                    session._submit_on_loop(f"Question {i}?")
        with (
            patch.object(live_session, "AudioCapture", Audio),
            patch.object(live_session, "Orchestrator", Orch),
            patch.object(live_session, "SpeechToText", Speech),
            patch.object(live_session, "SETTINGS", replace(SETTINGS, speech_reconnect_base_ms=1)),
        ):
            await session._run()
        data = session.snapshot(heartbeat=False)
        self.assertEqual(len(orch_instances), 1)
        self.assertEqual(len(epochs), 2)
        self.assertTrue(all(a.closed for a in audio_instances))
        self.assertEqual(data["health"]["answered_turns"], 120)
        self.assertEqual(data["health"]["recovered_connections"], 1)
        self.assertEqual(len(data["turns"]), 50)
        self.assertEqual(data["turns"][0]["turn_id"], 71)
        self.assertEqual(data["turns"][-1]["turn_id"], 120)

    async def test_watchdog_during_reconnect(self):
        session = LiveSession(heartbeat_timeout=.01)
        session._last_heartbeat = 0
        session._event({"type":"speech_reconnecting", "reconnect_attempts":1})
        await session._watchdog()
        self.assertEqual(session.snapshot(heartbeat=False)["status"], "stopping")
        self.assertTrue(session._stop_requested.is_set())

    def test_stop_during_reconnect(self):
        session = LiveSession()
        session._event({"type":"speech_reconnecting", "reconnect_attempts":1})
        self.assertTrue(session.stop())
        self.assertEqual(session.snapshot()["status"], "stopping")
        self.assertTrue(session._stop_requested.is_set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
