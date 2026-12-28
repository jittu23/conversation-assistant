"""Offline tests. No microphone, API requests or additional dependencies."""
import asyncio
import json
import time
import unittest
from collections import Counter
from pathlib import Path

from app.config import Config
from app.core.speech_to_text import SpeechToText
from app.core.transcript_aligner import TranscriptAligner, select_nova_candidate


def word(text, start, end):
    return {"word": text, "punctuated_word": text, "start": start, "end": end}


def flux_turn(received_at=10.0):
    return {
        "received_at": received_at,
        "audio_start": 1.0,
        "audio_end": 2.0,
        "transcript": "original",
        "words": [word("original", 1.12, 1.8)],
    }


def nova(received_at, words, final=False, start=1.0, end=2.0):
    return {
        "received_at": received_at,
        "audio_start": start,
        "audio_end": end,
        "is_final": final,
        "words": words,
    }


class AlignmentTests(unittest.TestCase):

    def test_word_boundaries_and_no_future_events(self):
        events = [
            nova(10.1, [
                word("previous", 0.6, 0.9),
                word("current", 1.12, 1.8),
                word("next", 2.1, 2.3),
            ], start=0.5, end=2.4),
            nova(10.6, [word("corrected", 1.12, 1.8)], final=True),
        ]
        self.assertEqual(
            select_nova_candidate(flux_turn(), events, 10.3),
            ("nova_interim", "current"),
        )
        self.assertEqual(
            select_nova_candidate(flux_turn(), events, 10.7),
            ("nova_final", "corrected"),
        )

    def test_reject_partial_audio(self):
        events = [nova(10.1, [word("partial", 1.1, 1.4)], end=1.5)]
        self.assertIsNone(select_nova_candidate(flux_turn(), events, 10.5))

    def test_reject_missing_prefix_and_gaps(self):
        turn = flux_turn()
        events = [
            nova(10.1, [word("tail", 1.85, 1.99)], start=1.8, final=True),
        ]
        self.assertIsNone(select_nova_candidate(turn, events, 10.5))

    def test_latest_interim_and_final_prefix(self):
        events = [
            nova(10.1, [word("first", 1.1, 1.3)], final=True, end=1.4),
            nova(10.2, [word("wrong", 1.5, 1.8)], start=1.4),
            nova(10.3, [word("second", 1.5, 1.8)], start=1.4),
        ]
        self.assertEqual(
            select_nova_candidate(flux_turn(), events, 10.4),
            ("nova_interim", "first second"),
        )

    def test_actual_recording_replay(self):
        path = Path("recordings/parallel_stt_results.json")
        if not path.exists():
            self.skipTest("Saved parallel STT benchmark not present")
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        turns = [
            e for e in data["flux_events"]
            if e["event"] == "EndOfTurn" and e["transcript"]
        ]
        events = data["nova_events"]
        counts = Counter()
        waits = []
        for i, turn in enumerate(turns, 1):
            at = turn["received_at"]
            soft, hard = at + 0.300, at + 0.500
            times = sorted({
                at, soft, hard,
                *(e["received_at"] for e in events
                  if at <= e["received_at"] <= hard),
            })
            selected = None
            for cutoff in times:
                candidate = select_nova_candidate(turn, events, cutoff)
                if candidate and (candidate[0] == "nova_final" or cutoff >= soft):
                    selected = candidate
                    break
                if cutoff >= hard:
                    selected = ("flux", turn["transcript"])
                    break
            source, text = selected
            delay = (cutoff - at) * 1000
            counts[source] += 1
            waits.append(delay)
            self.assertTrue(text.strip())
            self.assertLessEqual(delay, 500.01)
            print(f"REPLAY {i:02d} {source:12s} {delay:6.1f} ms | {text}")
        self.assertEqual(sum(counts.values()), len(turns))
        if waits:
            print("Adaptive replay sources:", dict(counts))
            print(f"Mean simulated alignment wait: {sum(waits) / len(waits):.1f} ms")


class FakeAudio:
    def __init__(self, chunks=()):
        self.chunks = list(chunks)

    def read(self, timeout):
        if self.chunks:
            return self.chunks.pop(0)
        time.sleep(min(timeout, 0.005))
        return None


class FakeSocket:
    def __init__(self, messages=()):
        self.messages = list(messages)
        self.sent = []
        self.closed = False

    async def send(self, payload):
        self.sent.append(payload)

    async def close(self):
        self.closed = True

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.messages:
            return json.dumps(self.messages.pop(0))
        raise StopAsyncIteration


async def cancel_tasks(*tasks):
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


class AsyncTests(unittest.IsolatedAsyncioTestCase):

    async def test_immediate_final(self):
        aligner = TranscriptAligner(soft_wait=0.1, hard_wait=0.2)
        now = time.perf_counter()
        aligner.add_nova(nova(now - 0.001, [word("confirmed", 1.1, 1.8)], final=True))
        response = await aligner.resolve(flux_turn(now))
        self.assertEqual(response.source, "nova_final")
        self.assertEqual(response.transcript, "confirmed")
        self.assertLess(response.wait_seconds, 0.1)

    async def test_interim_waits_for_soft_deadline(self):
        aligner = TranscriptAligner(soft_wait=0.025, hard_wait=0.1)
        now = time.perf_counter()
        aligner.add_nova(nova(now, [word("tentative", 1.1, 1.8)]))
        response = await aligner.resolve(flux_turn(now))
        self.assertEqual(response.source, "nova_interim")
        self.assertGreaterEqual(response.wait_seconds, 0.02)

    async def test_final_arrives_before_soft_deadline(self):
        aligner = TranscriptAligner(soft_wait=0.1, hard_wait=0.2)
        now = time.perf_counter()
        async def arrival():
            await asyncio.sleep(0.01)
            aligner.add_nova(nova(time.perf_counter(), [word("confirmed", 1.1, 1.8)], final=True))

        task = asyncio.create_task(arrival())
        try:
            response = await aligner.resolve(flux_turn(now))
            self.assertEqual(response.source, "nova_final")
        finally:
            await task

    async def test_hard_deadline_fallback(self):
        aligner = TranscriptAligner(soft_wait=0.02, hard_wait=0.04)
        response = await aligner.resolve(flux_turn(time.perf_counter()))
        self.assertEqual(response.source, "flux")
        self.assertEqual(response.reason, "alignment_deadline")

    async def test_optional_socket_failure(self):
        service = SpeechToText(FakeAudio())
        socket = FakeSocket([{"type": "Error", "message": "mock network failure"}])
        await asyncio.wait_for(service._run_nova(socket), timeout=1)
        self.assertTrue(service.nova_disabled.is_set())
        self.assertTrue(socket.closed)
        response = await service.aligner.resolve(flux_turn(time.perf_counter()))
        self.assertEqual(response.source, "flux")
        self.assertEqual(response.reason, "nova_unavailable")

    async def test_same_audio_both_streams(self):
        size = Config.TARGET_SAMPLE_RATE * 80 // 1000 * 2
        chunks = [bytes([i]) * size for i in (1, 2, 3)]
        service = SpeechToText(FakeAudio(chunks))
        primary, secondary = FakeSocket(), FakeSocket()
        sender = asyncio.create_task(service.send_audio(primary))
        nova_sender = asyncio.create_task(service._send_nova(secondary))
        try:
            async def wait_for_send():
                while len(secondary.sent) < 3 or len(primary.sent) < 3:
                    await asyncio.sleep(0.005)
            await asyncio.wait_for(wait_for_send(), timeout=1)
            self.assertEqual(primary.sent, chunks)
            self.assertEqual(secondary.sent, chunks)
            self.assertEqual(service.bytes_sent, service.nova_bytes_sent)
        finally:
            await cancel_tasks(sender, nova_sender)

    async def test_nova_backpressure_does_not_block_flux(self):
        size = Config.TARGET_SAMPLE_RATE * 80 // 1000 * 2
        chunks = [bytes([i]) * size for i in range(12)]
        service = SpeechToText(FakeAudio(chunks))
        primary = FakeSocket()
        sender = asyncio.create_task(service.send_audio(primary))
        try:
            async def wait_for_send():
                while len(primary.sent) < len(chunks):
                    await asyncio.sleep(0.005)
            await asyncio.wait_for(wait_for_send(), timeout=1)
            self.assertEqual(primary.sent, chunks)
            self.assertTrue(service.nova_disabled.is_set())
        finally:
            await cancel_tasks(sender)

    async def test_nova_result_parsed_and_dispatched(self):
        submitted = []
        service = SpeechToText(FakeAudio(), lambda text: submitted.append(text) or True)
        nova_event = {
            "type": "Results", "is_final": True, "speech_final": True,
            "start": 1.0, "duration": 1.0,
            "channel": {"alternatives": [{"transcript": "What is RAG?",
                "words": [word("What", 1.1, 1.2), word("is", 1.3, 1.4),
                          word("RAG?", 1.5, 1.8)]}]},
        }
        flux_event = {
            "type": "TurnInfo", "event": "EndOfTurn", "turn_index": 1,
            "transcript": "Hotel's rag", "audio_window_start": 1.0,
            "audio_window_end": 2.0, "words": [word("Hotel's", 1.1, 1.3),
                                               word("rag", 1.4, 1.8)],
        }
        dispatcher = asyncio.create_task(service.dispatch_turns())
        try:
            await service._receive_nova(FakeSocket([nova_event]))
            await service.receive_transcription(FakeSocket([flux_event]))
            await asyncio.wait_for(service.turn_queue.join(), timeout=1)
            self.assertEqual(submitted, ["What is RAG?"])
            self.assertEqual(service.alignment_sources["nova_final"], 1)
        finally:
            await cancel_tasks(dispatcher)

    async def test_duplicate_turn_submitted_once(self):
        submitted = []
        service = SpeechToText(FakeAudio(), lambda text: submitted.append(text) or True)
        service.disable_nova("test")
        event = {
            "type": "TurnInfo", "event": "EndOfTurn", "turn_index": 3,
            "transcript": "What is RAG?",
            "audio_window_start": 1.0, "audio_window_end": 2.0,
            "words": [word("What", 1.1, 1.2), word("RAG?", 1.6, 1.9)],
        }
        dispatcher = asyncio.create_task(service.dispatch_turns())
        try:
            await service.receive_transcription(FakeSocket([event, event]))
            await asyncio.wait_for(service.turn_queue.join(), timeout=1)
            self.assertEqual(submitted, ["What is RAG?"])
            self.assertEqual(service.final_turns, 1)
            self.assertEqual(service.submitted_turns, 1)
        finally:
            await cancel_tasks(dispatcher)


if __name__ == "__main__":
    unittest.main(verbosity=2)
