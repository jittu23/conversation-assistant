"""Offline personalized-context and dual-transcript tests."""
import asyncio
import io
import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from app.core.document_loader import extract_document
from app.core.latency_tracker import TurnTiming
from app.core.llm_service import LLMService
from app.core.orchestrator import Orchestrator
from app.core.live_session import LiveSession
from app.core.session_profile import SessionProfile, build_question_input, MAX_CONTEXT_CHARS


def sample_timing(flux, nova):
    now = time.perf_counter()
    return TurnTiming(now - .5, now - .2, now, "nova_final",
                      "portaudio_adc", .7, flux, nova)


class ProfileTests(unittest.TestCase):
    def make_llm(self, profile):
        llm = LLMService.__new__(LLMService)
        llm.system_prompt = "Test system instructions"
        llm.session_profile = None
        llm.set_session_profile(profile)
        return llm

    def test_empty_profile_preserves_original_messages(self):
        llm = self.make_llm(SessionProfile())
        history = [{"role": "user", "content": "Earlier question"}]
        self.assertEqual(llm.build_messages("New question", history), [
            {"role": "system", "content": "Test system instructions"},
            history[0],
            {"role": "user", "content": "New question"},
        ])

    def test_reference_fields_are_separate_and_prefix_is_stable(self):
        profile = SessionProfile(resume="Built a Python service.",
                                 job_description="Requires SAP experience.",
                                 project_details="Implemented a cache.")
        llm = self.make_llm(profile)
        a = llm.build_messages("Tell me about yourself")
        b = llm.build_messages("What is SAP?")
        self.assertEqual(a[:2], b[:2])
        self.assertEqual(a[1]["role"], "user")
        reference = json.loads(a[1]["content"].split("\n", 1)[1])
        self.assertEqual(reference["candidate_resume"], "Built a Python service.")
        self.assertEqual(reference["target_job_description"], "Requires SAP experience.")
        self.assertEqual(reference["candidate_project_notes"], "Implemented a cache.")

    def test_profile_limit_does_not_silently_truncate(self):
        with self.assertRaises(ValueError):
            SessionProfile(resume="x" * (MAX_CONTEXT_CHARS + 1))

    def test_conflicting_hypotheses(self):
        q = build_question_input("What is rug?", sample_timing("What is RAG?", "What is rug?"))
        payload = json.loads(q)
        self.assertEqual(payload["flux_transcript"], "What is RAG?")
        self.assertEqual(payload["nova_transcript"], "What is rug?")
        self.assertEqual(payload["type"], "speech_recognition_alternatives")

    def test_matching_hypotheses_and_typed_question(self):
        self.assertEqual(
            build_question_input("What is RAG?", sample_timing("What is RAG", "What is RAG?")),
            "What is RAG?",
        )
        self.assertEqual(build_question_input("Typed question"), "Typed question")
        self.assertEqual(
            build_question_input("Flux only", sample_timing("Flux only", None)),
            "Flux only",
        )

    def test_txt_extraction(self):
        self.assertEqual(extract_document("resume.txt", b"Python developer."), "Python developer.")

    def test_docx_extraction(self):
        from docx import Document
        doc = Document()
        doc.add_paragraph("Python developer.")
        table = doc.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Project"
        table.cell(0, 1).text = "Search service"
        buf = io.BytesIO()
        doc.save(buf)
        text = extract_document("resume.docx", buf.getvalue())
        self.assertIn("Python developer.", text)
        self.assertIn("Search service", text)

    def test_blank_pdf_explains_no_text(self):
        from pypdf import PdfWriter
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        buf = io.BytesIO()
        writer.write(buf)
        with self.assertRaisesRegex(ValueError, "No readable text"):
            extract_document("blank.pdf", buf.getvalue())


class FusionTests(unittest.IsolatedAsyncioTestCase):
    async def test_session_profile_reaches_llm_before_stream_starts(self):
        profile = SessionProfile(resume="Built a Python service.", job_description="Python engineer")
        observed = []
        class FakeAudio:
            def stop(self):
                pass
        class FakeOrch:
            def __init__(self, on_event=None):
                self.llm = SimpleNamespace(set_session_profile=lambda p: observed.append(p))
                self.latency = SimpleNamespace(summary=lambda: {})
            async def start(self):
                pass
            async def stop(self):
                pass
            def submit_turn(self, text, timing=None):
                return True
        class FakeSpeech:
            def __init__(self, **kwargs):
                assert observed == [profile]
                self.on_event = kwargs["on_event"]
            async def run(self):
                self.on_event({"type": "listening"})
                await asyncio.Event().wait()
        session = LiveSession(heartbeat_timeout=5)
        with (
            patch("app.core.live_session.AudioCapture", FakeAudio),
            patch("app.core.live_session.Orchestrator", FakeOrch),
            patch("app.core.live_session.SpeechToText", FakeSpeech),
        ):
            self.assertTrue(session.start(profile))
            try:
                for _ in range(100):
                    if session.snapshot()["status"] == "listening":
                        break
                    await asyncio.sleep(.01)
                self.assertEqual(session.snapshot()["status"], "listening")
                self.assertEqual(observed, [profile])
            finally:
                session.stop()
                await asyncio.to_thread(session._thread.join, 3)
        self.assertEqual(session.snapshot()["status"], "stopped")

    async def test_one_answer_request_and_context_preserves_both(self):
        llm = MagicMock(last_finish_reason="stop", last_first_content_time=0., last_total_time=0.)
        llm.generate_response = AsyncMock(return_value="Retrieval-Augmented Generation.")
        llm.close = AsyncMock()
        detector = MagicMock()
        detector.evaluate.return_value = SimpleNamespace(should_process=True, text="What is rug?")
        detector.is_skip_response.return_value = False
        context = MagicMock()
        context.get_history.return_value = []
        context.get_statistics.return_value = {}
        with (
            patch("app.core.orchestrator.LLMService", return_value=llm),
            patch("app.core.orchestrator.QuestionDetector", return_value=detector),
            patch("app.core.orchestrator.ContextManager", return_value=context),
        ):
            orch = Orchestrator()
        await orch.start()
        try:
            self.assertTrue(orch.submit_turn("What is rug?", sample_timing("What is RAG?", "What is rug?")))
            await asyncio.wait_for(orch.turn_queue.join(), 1)
            self.assertEqual(llm.generate_response.await_count, 1)
            question = llm.generate_response.await_args.kwargs["question"]
            self.assertEqual(json.loads(question)["flux_transcript"], "What is RAG?")
            self.assertEqual(context.add_turn.call_args.args[0], question)
            self.assertEqual(orch.generated_answers, 1)
        finally:
            await orch.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
