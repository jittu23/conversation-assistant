"""Offline verification of suggestions, consent boundaries and STT params."""
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from urllib.parse import urlsplit, parse_qs

from websockets.exceptions import InvalidStatus
from websockets.http11 import Response
from websockets.datastructures import Headers

from app.core.speech_vocabulary import suggest_terms, validate_terms, MAX_TERMS, MAX_TERM_BYTES
from app.core.speech_to_text import build_url, SpeechToText
from app.core.session_profile import SessionProfile
from app.core.knowledge_index import KnowledgeIndex, KnowledgeDocument


class VocabularyTests(unittest.TestCase):
    def test_no_context_no_bias(self):
        self.assertEqual(suggest_terms(SessionProfile()), ())

    def test_project_and_domain_terms(self):
        profile = SessionProfile(
            resume="Implemented LangGraph and Neo4j.\nEmail: person@example.test",
            job_description="LightGBM and numerical optimization with Kedro",
            project_details="Project Name: Orchid AI Platform\nUses Redis and PostgreSQL.",
        )
        index = KnowledgeIndex([KnowledgeDocument("technical.txt", "Cross-encoder reranking improves RAG.")])
        terms = suggest_terms(profile, index)
        for expected in ("Orchid AI Platform", "Orchid", "LightGBM", "Kedro", "Redis",
                         "PostgreSQL", "LangGraph", "Neo4j", "cross-encoder", "RAG"):
            self.assertIn(expected, terms)
        self.assertFalse(any("example" in t for t in terms))
        self.assertNotIn("Docker", terms)
        self.assertLessEqual(len(terms), MAX_TERMS)

    def test_project_from_knowledge(self):
        index = KnowledgeIndex([KnowledgeDocument("test.txt", "Project Name: Orchid AI Platform\nCache TTL is 47 seconds.")])
        self.assertIn("Orchid AI Platform", suggest_terms(None, index))
        self.assertIn("Orchid", suggest_terms(None, index))

    def test_validation_dedupe_and_privacy(self):
        self.assertEqual(validate_terms([" Redis ", "redis", "C++", "cross-encoder"]), ("Redis", "C++", "cross-encoder"))
        for invalid in ("person@example.test", "https://example.test", "1234567890", "password abc",
                        "a"*28, "Redis&model=other"):
            with self.subTest(term=invalid), self.assertRaises(ValueError):
                validate_terms([invalid])
        with self.assertRaises(ValueError):
            validate_terms("Redis")

    def test_budget_enforced(self):
        with self.assertRaises(ValueError):
            validate_terms([f"Term {i}" for i in range(MAX_TERMS + 1)])
        with self.assertRaises(ValueError):
            validate_terms([f"Large vocabulary specimen number {i}" for i in range(20)])

    def test_suggestions_bounded(self):
        profile = SessionProfile(job_description=" ".join(f"({chr(65+i//26)}{chr(65+i%26)}X)" for i in range(100)))
        terms = suggest_terms(profile)
        self.assertLessEqual(len(terms), MAX_TERMS)
        self.assertLessEqual(sum(len(t.encode())+1 for t in terms), MAX_TERM_BYTES)
        self.assertEqual(validate_terms(terms), terms)

    def test_urls_preserve_models_and_repeat_keyterms(self):
        for model, endpoint in (("flux-general-en", "/v2/listen"), ("nova-3", "/v1/listen")):
            original = urlsplit(build_url(model, 16000))
            new = urlsplit(build_url(model, 16000, ["Orchid AI Platform", "C++", "Redis"]))
            self.assertEqual(new.path, endpoint)
            params = parse_qs(new.query)
            self.assertEqual(params.pop("keyterm"), ["Orchid AI Platform", "C++", "Redis"])
            self.assertEqual(params.pop("redact_usage"), ["true"])
            self.assertEqual(params, parse_qs(original.query))
            self.assertNotIn("keyterm", parse_qs(original.query))

    def test_no_text_replacement(self):
        service = SpeechToText(SimpleNamespace(), keyterms=["Orchid"])
        self.assertEqual(service.keyterms, ("Orchid",))
        self.assertIn("keyterm=Orchid", service.url)
        self.assertIn("keyterm=Orchid", service.nova_url)


class SocketTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejected_parameters_retry_plain_before_audio(self):
        events = []
        service = SpeechToText(SimpleNamespace(), keyterms=["Orchid"], on_event=events.append)
        socket = object()
        rejection = InvalidStatus(Response(400, "Bad Request", Headers()))
        with patch("app.core.speech_to_text.connect", new=AsyncMock(side_effect=[rejection, socket])) as connect:
            self.assertIs(await service._open_socket("flux-general-en", {}), socket)
            self.assertIn("keyterm=", connect.await_args_list[0].args[0])
            self.assertNotIn("keyterm=", connect.await_args_list[1].args[0])
        self.assertEqual(events[-1], {"type": "vocabulary_status", "model": "flux-general-en", "count": 0})

    async def test_do_not_retry_authentication_failure(self):
        service = SpeechToText(SimpleNamespace(), keyterms=["Orchid"])
        rejection = InvalidStatus(Response(401, "Unauthorized", Headers()))
        with patch("app.core.speech_to_text.connect", new=AsyncMock(side_effect=rejection)) as connect:
            with self.assertRaises(InvalidStatus):
                await service._open_socket("nova-3", {})
            self.assertEqual(connect.await_count, 1)

    async def test_success_reports_hint_count(self):
        events = []
        service = SpeechToText(SimpleNamespace(), keyterms=["Orchid", "Redis"], on_event=events.append)
        with patch("app.core.speech_to_text.connect", new=AsyncMock(return_value=object())) as connect:
            await service._open_socket("nova-3", {})
            self.assertEqual(connect.await_count, 1)
        self.assertEqual(events[-1]["count"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
