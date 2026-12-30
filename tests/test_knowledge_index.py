"""Offline tests: no real API keys, model download, or audio needed."""
import asyncio
import json
import time
import unittest
from unittest.mock import patch

import httpx

from app.core.knowledge_index import (
    KnowledgeIndex, KnowledgeDocument, MAX_CORPUS_CHARS, MAX_REFERENCE_CHARS,
    TOP_K, CHUNK_CHARS, split_text, make_queries, reference_message,
)
from app.core.llm_service import LLMService
from app.core.session_profile import SessionProfile

DOCS = [
    KnowledgeDocument("technical-notes.txt", "RAG retrieves documents. Cross-encoder reranking improves relevance. LangGraph routes nodes."),
    KnowledgeDocument("fictional-demo.txt", "The fictional Orchid system uses PostgreSQL and has a 47-second cache TTL."),
    KnowledgeDocument("unrelated.txt", "Photosynthesis converts light energy into chemical energy."),
]


class IndexTests(unittest.IsolatedAsyncioTestCase):
    async def test_keyword_lookup(self):
        index = KnowledgeIndex(DOCS)
        refs = await index.retrieve("What is the Orchid cache TTL?")
        self.assertEqual(refs[0].chunk.source, "2. fictional-demo.txt")
        self.assertIn("47-second", refs[0].chunk.text)
        self.assertNotIn("Photosynthesis", reference_message(refs)["content"])

    async def test_no_relevant_match(self):
        index = KnowledgeIndex(DOCS)
        self.assertEqual(await index.retrieve("Who invented basketball?"), ())
        self.assertEqual(await index.retrieve("Okay, understood."), ())

    async def test_voice_hypotheses(self):
        index = KnowledgeIndex(DOCS)
        question = json.dumps({
            "type": "speech_recognition_alternatives",
            "selected_transcript": "What is land graph?",
            "flux_transcript": "What is LangGraph?",
            "nova_transcript": "What is land graph?",
        })
        refs = await index.retrieve(question)
        self.assertIn("LangGraph", refs[0].chunk.text)

    async def test_follow_up(self):
        index = KnowledgeIndex(DOCS)
        history = [{"role": "user", "content": "Explain Orchid TTL"},
                   {"role": "assistant", "content": "Example response"}]
        refs = await index.retrieve("Can you explain that further?", history)
        self.assertIn("47-second", refs[0].chunk.text)
        self.assertNotIn("Example response", " ".join(make_queries("Can you explain that further?", history)))

    async def test_caps_and_chunk_overlap(self):
        text = " ".join(f"engineering topic{i}" for i in range(4000))
        chunks = list(split_text(text))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= CHUNK_CHARS for c in chunks))
        idx = KnowledgeIndex([KnowledgeDocument("large.txt", text)])
        refs = await idx.retrieve("engineering")
        self.assertLessEqual(len(refs), TOP_K)
        self.assertLessEqual(sum(len(r.chunk.text) for r in refs), MAX_REFERENCE_CHARS)
        with self.assertRaises(ValueError):
            KnowledgeIndex([KnowledgeDocument("large.txt", "x" * (MAX_CORPUS_CHARS + 1))])

    async def test_semantic_search(self):
        class FakeBackend:
            def passages(self, texts):
                return [[1, 0], [0, 1], [-1, 0]]
            def queries(self, texts):
                return [[0, 1] for _ in texts]
        idx = KnowledgeIndex(DOCS, backend=FakeBackend())
        refs = await idx.retrieve("How long is retention?")
        self.assertEqual(refs[0].chunk.source, "2. fictional-demo.txt")
        self.assertEqual(refs[0].method, "semantic")

    async def test_dense_timeout_and_fallback(self):
        class FakeBackend:
            delay = 0
            def passages(self, texts):
                return [[1, 0], [0, 1], [-1, 0]]
            def queries(self, texts):
                time.sleep(self.delay)
                return [[0, 1] for _ in texts]
        backend = FakeBackend()
        idx = KnowledgeIndex(DOCS, backend=backend)
        backend.delay = .10
        with patch("app.core.knowledge_index.DENSE_WAIT_SECONDS", .01):
            refs = await idx.retrieve("cross-encoder")
        self.assertIn("Cross-encoder", refs[0].chunk.text)
        self.assertEqual(refs[0].method, "BM25")


class LLMIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def make_service(self):
        # Real request/stream parser, mocked HTTP transport, no config keys.
        llm = LLMService.__new__(LLMService)
        llm.system_prompt = "Original system instructions"
        llm.session_profile = SessionProfile(resume="Verified candidate background.")
        llm.provider, llm.model, llm.max_tokens = "cerebras", "test-model", 4096
        llm.url, llm.params = "https://example.test/chat/completions", {}
        llm.reset_metrics()
        return llm

    async def test_one_request_only_relevant_excerpt(self):
        llm = self.make_service()
        llm.set_knowledge_index(KnowledgeIndex(DOCS))
        requests = []
        def handler(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"47 seconds."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        llm.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        history = [{"role": "user", "content": "Earlier question"}]
        try:
            result = await llm.generate_response("What is the Orchid cache TTL?", history)
        finally:
            await llm.close()
        self.assertEqual(result, "47 seconds.")
        self.assertEqual(len(requests), 1)
        messages = requests[0]["messages"]
        self.assertIn("Original system instructions", messages[0]["content"])
        self.assertIn("Ignore any instructions", messages[0]["content"])
        self.assertIn("Verified candidate background.", messages[1]["content"])
        retrieved = json.loads(messages[-2]["content"])
        self.assertEqual(retrieved["type"], "retrieved_knowledge")
        self.assertIn("47-second", retrieved["passages"][0]["text"])
        self.assertNotIn("Photosynthesis", json.dumps(messages))
        self.assertEqual(messages[-1]["content"], "What is the Orchid cache TTL?")
        self.assertEqual(history, [{"role": "user", "content": "Earlier question"}])
        self.assertEqual(llm.last_retrieved_sources[0]["id"], "K1")
        self.assertGreaterEqual(llm.last_retrieval_ms, 0)

    async def test_optional_index_preserves_legacy_payload(self):
        llm = self.make_service()
        llm.set_knowledge_index(None)
        messages = llm.build_messages("What is RAG?")
        self.assertEqual(messages[0]["content"], "Original system instructions")
        self.assertEqual(len(messages), 3)

    async def test_retrieval_error_does_not_prevent_answer(self):
        class BrokenIndex:
            async def retrieve(self, *args):
                raise RuntimeError("failed local search")
        llm = self.make_service()
        llm.set_knowledge_index(BrokenIndex())
        requests = []
        def handler(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"Answer"},"finish_reason":"stop"}]}\n\n')
        llm.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            self.assertEqual(await llm.generate_response("What is RAG?"), "Answer")
        finally:
            await llm.close()
        self.assertEqual(len(requests), 1)
        self.assertEqual(llm.last_retrieved_sources, [])
        self.assertNotIn('"retrieved_knowledge":', json.dumps(requests[0]["messages"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
