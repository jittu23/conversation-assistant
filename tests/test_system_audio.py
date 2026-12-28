"""Offline system audio tests. No capture hardware or API calls."""
import asyncio
import queue
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from app.core.system_audio_capture import (
    LoopbackError, StreamingPCMResampler, SystemAudioCapture,
)
from app.core.live_session import LiveSession


class ResamplerTests(unittest.TestCase):
    def test_split_chunks_match_whole_buffer(self):
        for rate in (44100, 48000, 96000):
            with self.subTest(rate=rate):
                signal = 12000 * np.sin(2 * np.pi * 500 * np.arange(rate) / rate)
                expected, _ = StreamingPCMResampler(rate, 16000).convert(signal)
                stream = StreamingPCMResampler(rate, 16000)
                parts = []
                index = 0
                for length in (1, 7, 884, 13, 101, 3, 240, 10):
                    pcm, _ = stream.convert(signal[index:index + length])
                    parts.append(pcm)
                    index += length
                pcm, _ = stream.convert(signal[index:])
                parts.append(pcm)
                self.assertEqual(len(expected), 32000)
                self.assertEqual(len(b"".join(parts)), 32000)
                # Floating-point filtering can differ by rounding at one LSB.
                actual = np.frombuffer(b"".join(parts), dtype="<i2").astype(int)
                reference = np.frombuffer(expected, dtype="<i2").astype(int)
                self.assertLessEqual(np.max(np.abs(actual-reference)), 1)

    def test_silence_and_reset(self):
        stream = StreamingPCMResampler(48000, 16000)
        stream.convert(np.full(960, 12345))
        stream.reset()
        data, offset = stream.convert(np.zeros(960))
        self.assertEqual(data, bytes(640))
        self.assertEqual(offset, 0)

    def test_reject_unsupported_sample_rate(self):
        with self.assertRaises(ValueError):
            StreamingPCMResampler(8000, 16000)

    def test_alias_attenuation(self):
        rate = 48000
        def rms(frequency):
            x = 10000 * np.sin(2 * np.pi * frequency * np.arange(rate) / rate)
            pcm, _ = StreamingPCMResampler(rate, 16000).convert(x)
            a = np.frombuffer(pcm, dtype="<i2")[1000:].astype(float)
            return np.sqrt(np.mean(a*a))
        self.assertGreater(rms(1000), 6000)
        self.assertLess(rms(14000), rms(1000) * .05)


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.stream = MagicMock()
        self.stream.is_active.return_value = True
        self.engine = MagicMock()
        self.engine.open.return_value = self.stream
        self.engine.get_default_wasapi_loopback.return_value = dict(
            name="Mock Windows output [Loopback]", defaultSampleRate=44100,
            maxInputChannels=2, index=42, isLoopbackDevice=True,
        )
        self.backend = SimpleNamespace(
            PyAudio=MagicMock(return_value=self.engine), paInt16=8,
            paContinue=0, paComplete=1, paAbort=2,
        )
        self.patchers = [
            patch("app.core.system_audio_capture._load_backend", return_value=self.backend),
            patch("app.core.system_audio_capture.Config.TARGET_SAMPLE_RATE", 16000),
        ]
        for p in self.patchers:
            p.start()
        self.capture = SystemAudioCapture()
        self.addCleanup(self.capture.stop)
        for p in self.patchers:
            self.addCleanup(p.stop)

    def feed(self, left=1000, right=3000, n=882):
        samples = np.column_stack([np.full(n,left),np.full(n,right)]).astype("<i2")
        return self.capture._audio_callback(
            samples.tobytes(), n,
            {"input_buffer_adc_time": 1.0, "current_time": 1.02},
            0,
        )

    def test_default_loopback_only_and_native_format(self):
        self.capture.start()
        self.engine.get_default_wasapi_loopback.assert_called_once()
        kwargs = self.engine.open.call_args.kwargs
        self.assertTrue(kwargs["input"])
        self.assertEqual(kwargs["input_device_index"], 42)
        self.assertEqual(kwargs["rate"], 44100)
        self.assertEqual(kwargs["channels"], 2)
        self.assertFalse(kwargs["start"])
        self.stream.start_stream.assert_called_once()
        self.assertEqual(self.feed(), (None, 0))
        pcm = self.capture.read(.1)
        self.assertEqual(len(pcm), 640)
        a = np.frombuffer(pcm, dtype="<i2")
        self.assertAlmostEqual(float(a[-30:].mean()), 2000.0, delta=1)
        self.assertEqual(self.capture.last_chunk_timing.source, "loopback_portaudio_adc")

    def test_no_accidental_microphone_capture(self):
        self.engine.get_default_wasapi_loopback.return_value["isLoopbackDevice"] = False
        with self.assertRaises(LoopbackError):
            self.capture.start()
        self.engine.open.assert_not_called()
        self.engine.terminate.assert_called_once()

    def test_idle_silence_is_not_timestamped_and_real_audio_resumes(self):
        self.capture.start()
        self.capture._last_pcm_at = time.perf_counter() - .2
        data = self.capture.read(0)
        self.assertEqual(data, bytes(3200))
        self.assertIsNone(self.capture.last_chunk_timing)
        self.assertEqual(self.capture.synthetic_silence_chunks, 1)
        self.feed()
        self.assertEqual(len(self.capture.read(0)), 640)
        self.assertIsNotNone(self.capture.last_chunk_timing)

    def test_queue_drop_resets_resampling_state(self):
        self.capture.start()
        self.capture.audio_queue = queue.Queue(maxsize=1)
        self.feed()
        self.feed()  # drop
        self.assertEqual(self.capture.dropped_chunks, 1)
        self.capture.read(0)
        self.feed(left=0, right=0)
        self.assertEqual(self.capture.read(0), bytes(640))

    def test_startup_failure_releases_engine(self):
        self.stream.start_stream.side_effect = OSError("Mock driver error")
        with self.assertRaises(LoopbackError):
            self.capture.start()
        self.stream.close.assert_called_once()
        self.engine.terminate.assert_called_once()
        self.assertIsNone(self.capture.stream)

    def test_stop_idempotent(self):
        self.capture.start()
        self.capture.stop()
        self.capture.stop()
        self.stream.close.assert_called_once()
        self.engine.terminate.assert_called_once()
        self.assertIsNone(self.capture.read(0))

    def test_stopped_driver_detected(self):
        self.capture.start()
        self.stream.is_active.return_value = False
        with self.assertRaises(LoopbackError):
            self.capture.read(0)

    def test_bad_callback_frame_is_dropped(self):
        self.capture.start()
        self.capture._audio_callback(b"bad", 882, {}, 0)
        self.assertEqual(self.capture.dropped_chunks, 1)
        self.assertTrue(self.capture.audio_queue.empty())


def wait_for_status(session, expected, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if session.snapshot()["status"] == expected:
            return
        time.sleep(.01)
    raise AssertionError(f"Expected {expected}, got {session.snapshot()}")


class FakeSpeech:
    def __init__(self, *, audio_capture, on_timed_transcript, on_event):
        self.audio = audio_capture
        self.on_event = on_event

    async def run(self):
        self.audio.start()
        self.on_event({"type": "listening"})
        await asyncio.Event().wait()


class FakeOrchestrator:
    def __init__(self, on_event):
        self.latency = SimpleNamespace(summary=lambda: {})
    async def start(self):
        pass
    async def stop(self):
        pass
    def submit_turn(self, *args):
        return True


class SessionSourceTests(unittest.TestCase):
    def test_source_selection_and_legacy_default(self):
        microphone = MagicMock()
        system = MagicMock()
        worker = LiveSession()
        with (
            patch("app.core.live_session.AudioCapture", return_value=microphone) as mic_factory,
            patch("app.core.live_session.SystemAudioCapture", return_value=system) as sys_factory,
            patch("app.core.live_session.Orchestrator", FakeOrchestrator),
            patch("app.core.live_session.SpeechToText", FakeSpeech),
        ):
            try:
                self.assertTrue(worker.start(audio_source="system"))
                wait_for_status(worker, "listening")
                self.assertEqual(worker.snapshot()["audio_source"], "system")
                system.start.assert_called_once()
                mic_factory.assert_not_called()
                self.assertTrue(worker.stop())
                worker._thread.join(3)
                system.stop.assert_called_once()
                self.assertTrue(worker.start())
                wait_for_status(worker, "listening")
                self.assertEqual(worker.snapshot()["audio_source"], "microphone")
                microphone.start.assert_called_once()
                sys_factory.assert_called_once()
            finally:
                worker.stop()
                if worker._thread:
                    worker._thread.join(3)

    def test_invalid_source_rejected(self):
        with self.assertRaises(ValueError):
            LiveSession().start(audio_source="both")


if __name__ == "__main__":
    unittest.main(verbosity=2)
