"""Offline tests for capture-to-answer timestamp instrumentation."""
import asyncio
import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

from app.config import Config
from app.core.audio_capture import AudioCapture
from app.core.latency_tracker import (
    AudioTimeline, CaptureTiming, LatencyTracker,
    TurnTiming, estimate_capture_timing,
)
from app.core.orchestrator import Orchestrator
from app.core.speech_to_text import SpeechToText


class TimingTests(unittest.TestCase):
    def test_portaudio_clock_conversion(self):
        info = SimpleNamespace(inputBufferAdcTime=23.5, currentTime=23.58)
        timing = estimate_capture_timing(100.0, info, 960, 48000)
        self.assertEqual(timing.source, "portaudio_adc")
        self.assertAlmostEqual(timing.first_sample_at, 99.92)

    def test_driver_timestamp_fallback(self):
        info = SimpleNamespace(inputBufferAdcTime=0.0, currentTime=0.0)
        timing = estimate_capture_timing(100.0, info, 960, 48000)
        self.assertEqual(timing.source, "callback_estimate")
        self.assertAlmostEqual(timing.first_sample_at, 99.98)

    def test_capture_read_keeps_pcm_interface(self):
        audio = AudioCapture()
        frames = Config.INPUT_BLOCK_SIZE
        info = SimpleNamespace(inputBufferAdcTime=5.0, currentTime=5.08)
        with patch("app.core.audio_capture.time.perf_counter", return_value=100.0):
            audio._audio_callback(
                np.zeros((frames, 1), dtype=np.int16), frames, info, False
            )
        pcm = audio.read(timeout=0.01)
        self.assertIsInstance(pcm, bytes)
        self.assertEqual(len(pcm), ((frames + audio.ratio - 1) // audio.ratio) * 2)
        self.assertEqual(audio.last_chunk_timing.source, "portaudio_adc")
        self.assertAlmostEqual(audio.last_chunk_timing.first_sample_at, 99.92)

    def test_pcm_timeline_and_discontinuity(self):
        timeline = AudioTimeline(16000)
        timeline.append(320, CaptureTiming(100.0, "portaudio_adc"))
        # Actual microphone time jumps, but transmitted samples remain contiguous.
        timeline.append(320, CaptureTiming(100.08, "portaudio_adc"))
        self.assertAlmostEqual(timeline.locate_end(.02).first_sample_at, 100.02)
        self.assertAlmostEqual(timeline.locate_end(.03).first_sample_at, 100.09)
        self.assertIsNone(timeline.locate_end(.05))

    def test_missing_chunk_does_not_invent_timestamp(self):
        timeline = AudioTimeline(16000)
        timeline.append(320, None)
        timeline.append(320, CaptureTiming(50.0, "callback_estimate"))
        self.assertIsNone(timeline.locate_end(.01))
        self.assertAlmostEqual(timeline.locate_end(.03).first_sample_at, 50.01)

    def test_word_end_not_window_end(self):
        timeline = AudioTimeline(1000)
        timeline.append(1000, CaptureTiming(100.0, "portaudio_adc"))
        word_end, timing = timeline.last_word_end({
            "audio_start": 0.0, "audio_end": 1.0,
            "received_at": 101.5,
            "words": [{"start": .1, "end": .7, "word": "example"}],
        })
        self.assertAlmostEqual(word_end, .7)
        self.assertAlmostEqual(timing.first_sample_at, 100.7)

    def test_missing_words_leave_speech_time_unknown(self):
        timeline = AudioTimeline(1000)
        timeline.append(1000, CaptureTiming(100.0, "portaudio_adc"))
        self.assertEqual(timeline.last_word_end({"words": []}), (None, None))

    def test_future_timestamp_rejected(self):
        timeline = AudioTimeline(1000)
        timeline.append(1000, CaptureTiming(100.0, "portaudio_adc"))
        _, timing = timeline.last_word_end({
            "audio_start": 0, "audio_end": 1, "received_at": 100.5,
            "words": [{"start": .1, "end": .7}],
        })
        self.assertIsNone(timing)

    def test_bounded_timeline(self):
        timeline = AudioTimeline(1000, max_chunks=2)
        for i in range(3):
            timeline.append(100, CaptureTiming(100 + i * .1, "portaudio_adc"))
        self.assertIsNone(timeline.locate_end(.05))
        self.assertAlmostEqual(timeline.locate_end(.25).first_sample_at, 100.25)

    def test_summary_excludes_skips_and_unknown_timestamps(self):
        tracker = LatencyTracker()
        timing = TurnTiming(10.0, 10.6, 10.8, "nova_final", "portaudio_adc", .5)
        missing = TurnTiming(None, 10.6, 10.8, "flux", None, None)
        sample = tracker.observe(timing, 10.8, 10.9, 11.2, 11.5, "answered")
        self.assertAlmostEqual(sample.speech_to_flux_final_ms, 600)
        self.assertAlmostEqual(sample.flux_final_to_aligned_ms, 200)
        self.assertAlmostEqual(sample.speech_to_result_ms, 1500)
        tracker.observe(timing, 10.8, 10.9, None, 11.8, "skipped")
        tracker.observe(timing, 10.8, 10.9, None, 13.4, "answered")
        tracker.observe(missing, 10.8, 10.9, None, 11.0, "answered")
        summary = tracker.summary()
        self.assertEqual(summary["answered_turns_measured"], 2)
        self.assertEqual(summary["answered_turns_without_speech_timestamp"], 1)
        self.assertEqual(summary["answers_within_3_seconds"], 1)
        self.assertEqual(summary["outcomes"]["skipped"], 1)
        self.assertAlmostEqual(summary["estimated_speech_end_to_answer"]["p95_ms"], 3400)


class Socket:
    def __init__(self, messages):
        self.messages = iter(messages)
    def __aiter__(self):
        return self
    async def __anext__(self):
        try:
            return json.dumps(next(self.messages))
        except StopIteration:
            raise StopAsyncIteration


class AsyncTimingTests(unittest.IsolatedAsyncioTestCase):
    async def test_timed_callback_receives_audio_clock(self):
        submitted = []
        def callback(text, timing):
            submitted.append((text, timing))
            return True
        service = SpeechToText(object(), on_timed_transcript=callback)
        service.disable_nova("test")
        now = time.perf_counter()
        service.audio_timeline.append(
            Config.TARGET_SAMPLE_RATE, CaptureTiming(now - 1.2, "portaudio_adc")
        )
        event = {
            "type": "TurnInfo", "event": "EndOfTurn",
            "turn_index": 1, "transcript": "What is RAG?",
            "audio_window_start": 0.0, "audio_window_end": 1.0,
            "words": [{"start": .2, "end": .8, "word": "RAG?"}],
        }
        task = asyncio.create_task(service.dispatch_turns())
        try:
            await service.receive_transcription(Socket([event]))
            await asyncio.wait_for(service.turn_queue.join(), timeout=1)
            self.assertEqual(len(submitted), 1)
            text, timing = submitted[0]
            self.assertEqual(text, "What is RAG?")
            self.assertEqual(timing.clock_source, "portaudio_adc")
            self.assertAlmostEqual(timing.speech_end_at, now - .4)
            self.assertGreaterEqual(timing.aligned_at, timing.flux_final_at)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_orchestrator_print_and_legacy_submission(self):
        llm = MagicMock(
            last_finish_reason="stop",
            last_first_content_time=0.0,
            last_total_time=0.0,
        )
        llm.generate_response = AsyncMock(return_value="A test answer.")
        llm.close = AsyncMock()
        detector = MagicMock()
        detector.evaluate.return_value = SimpleNamespace(
            should_process=True, text="What is RAG?"
        )
        detector.is_skip_response.return_value = False
        context = MagicMock()
        context.add_turn.return_value = 1
        context.get_history.return_value = []
        context.get_statistics.return_value = {}
        context.get_turn_count.return_value = 1
        context.get_event_count.return_value = 1
        with (
            patch("app.core.orchestrator.LLMService", return_value=llm),
            patch("app.core.orchestrator.QuestionDetector", return_value=detector),
            patch("app.core.orchestrator.ContextManager", return_value=context),
        ):
            orchestrator = Orchestrator()
        await orchestrator.start()
        try:
            now = time.perf_counter()
            timing = TurnTiming(now - .5, now - .2, now, "nova_final", "portaudio_adc", .8)
            self.assertTrue(orchestrator.submit_turn("What is RAG?", timing))
            await asyncio.wait_for(orchestrator.turn_queue.join(), timeout=1)
            self.assertEqual(orchestrator.generated_answers, 1)
            self.assertEqual(orchestrator.latency.summary()["answered_turns_measured"], 1)
            self.assertTrue(orchestrator.submit_turn("Another question"))
            await asyncio.wait_for(orchestrator.turn_queue.join(), timeout=1)
            self.assertEqual(orchestrator.generated_answers, 2)
            self.assertEqual(orchestrator.latency.summary()["answered_turns_measured"], 1)
        finally:
            await orchestrator.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
