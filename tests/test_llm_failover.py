"""Offline controlled fault injection. No network, meeting or API keys."""
import asyncio
from dataclasses import replace
from datetime import datetime, timezone
from email.utils import format_datetime
import json
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from types import SimpleNamespace

import httpx

from app.core import llm_service
from app.core.llm_service import LLMError, LLMService
from app.core.llm_failover import groq_config, retry_after_seconds
from app.core.knowledge_index import KnowledgeIndex, KnowledgeDocument
from app.core.session_profile import SessionProfile
from app.core.orchestrator import Orchestrator
from app.core.live_session import LiveSession
from app.runtime_settings import SETTINGS


def sse(content="Answer", finish="stop"):
    return httpx.Response(200, text=(
        "data: " + json.dumps({"choices": [{"delta": {"content": content}, "finish_reason": finish}]})
        + "\n\ndata: [DONE]\n\n"
    ))


class ConfigTests(unittest.TestCase):
    def test_credentials_are_optional_and_model_configurable(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ValueError):
                groq_config()
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-only"}, clear=True):
            self.assertEqual(groq_config(), ("test-only", "openai/gpt-oss-120b"))
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-only", "GROQ_MODEL": "invalid model"}, clear=True):
            with self.assertRaises(ValueError):
                groq_config()

    def test_retry_after_formats(self):
        self.assertEqual(retry_after_seconds("12.5"), 12.5)
        self.assertEqual(retry_after_seconds("invalid"), 0.)
        self.assertEqual(retry_after_seconds("nan"), 0.)
        header = format_datetime(datetime.fromtimestamp(1060, tz=timezone.utc), usegmt=True)
        self.assertEqual(retry_after_seconds(header, wall_clock=lambda: 1000), 60)


class FailoverTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.llm = LLMService.__new__(LLMService)
        self.llm.system_prompt = "Fictional test instructions"
        self.llm.provider, self.llm.model, self.llm.max_tokens = "cerebras", "mock-primary", 4096
        self.llm.url, self.llm.params = "https://example.test/chat/completions", {}
        self.llm.session_profile = SessionProfile(
            resume="Built an experimental service.", job_description="Python engineer.",
        )
        self.llm.knowledge_index = None
        self.llm._primary_blocked_until = self.llm._groq_blocked_until = 0.
        self.llm.fallback_enabled = True
        self.llm._groq_model = "openai/gpt-oss-120b"
        self.primary_handler = lambda req: sse("Primary")
        self.groq_handler = lambda req: sse("Secondary")
        async def primary(req):
            self.requests.append(("primary", req.headers["authorization"], json.loads(req.content)))
            result = self.primary_handler(req)
            return await result if asyncio.iscoroutine(result) else result
        async def groq(req):
            self.requests.append(("groq", req.headers["authorization"], json.loads(req.content)))
            result = self.groq_handler(req)
            return await result if asyncio.iscoroutine(result) else result
        self.llm.client = httpx.AsyncClient(transport=httpx.MockTransport(primary),
                                            headers={"Authorization": "Bearer primary-test"})
        self.llm._groq_client = httpx.AsyncClient(transport=httpx.MockTransport(groq),
                                                  headers={"Authorization": "Bearer secondary-test"})
        self.llm.reset_metrics()

    async def asyncTearDown(self):
        await self.llm.close()

    async def ask(self, budget=2.0, history=None):
        return await self.llm.generate_with_failover("What is the Orchid cache TTL?", history or [], budget=budget)

    def routes(self):
        return [req[0] for req in self.requests]

    async def test_primary_success_no_extra_request(self):
        self.assertEqual(await self.ask(), ("Primary", 0))
        self.assertEqual(self.routes(), ["primary"])
        self.assertFalse(self.llm.last_fallback_used)
        self.assertEqual(self.llm.last_provider, "cerebras")

    async def test_429_preserves_same_messages_single_rag_and_key_isolation(self):
        index = KnowledgeIndex([KnowledgeDocument("fictional.txt", "Orchid cache TTL is 47 seconds.")])
        retrieve = AsyncMock(wraps=index.retrieve)
        self.llm.knowledge_index = SimpleNamespace(retrieve=retrieve)
        self.primary_handler = lambda req: httpx.Response(429, headers={"Retry-After": "60"})
        history = [{"role": "user", "content": "Previous question"}, {"role": "assistant", "content": "Previous answer"}]
        self.assertEqual(await self.ask(history=history), ("Secondary", 1))
        self.assertEqual(self.routes(), ["primary", "groq"])
        self.assertEqual(self.requests[0][1], "Bearer primary-test")
        self.assertEqual(self.requests[1][1], "Bearer secondary-test")
        self.assertEqual(self.requests[0][2]["messages"], self.requests[1][2]["messages"])
        self.assertIn("47 seconds", json.dumps(self.requests[1][2]["messages"]))
        self.assertEqual(self.requests[1][2]["model"], "openai/gpt-oss-120b")
        self.assertEqual(self.requests[1][2]["reasoning_effort"], "low")
        self.assertEqual(retrieve.await_count, 1)
        self.assertTrue(self.llm.last_retrieved_sources)
        self.assertTrue(self.llm.last_fallback_used)
        self.assertEqual(self.llm.last_failover_reason, "rate_limit")
        self.assertGreater(self.llm._primary_blocked_until - time.perf_counter(), 59.)
        self.assertEqual(await self.ask(), ("Secondary", 0))
        self.assertEqual(self.routes(), ["primary", "groq", "groq"])
        self.assertEqual(self.llm.last_failover_reason, "primary_cooldown")

    async def test_provider_returns_after_cooldown(self):
        self.primary_handler = lambda req: httpx.Response(503)
        self.assertEqual(await self.ask(), ("Secondary", 1))
        self.llm._primary_blocked_until = time.perf_counter() - .001
        self.primary_handler = lambda req: sse("Recovered")
        self.assertEqual(await self.ask(), ("Recovered", 0))
        self.assertEqual(self.routes(), ["primary", "groq", "primary"])

    async def test_network_connection_error(self):
        def disconnected(req):
            raise httpx.ConnectError("mock connection refused", request=req)
        self.primary_handler = disconnected
        self.assertEqual(await self.ask(), ("Secondary", 1))
        self.assertEqual(self.llm.last_failover_reason, "connection_error")

    async def test_empty_response_switches_without_cooldown(self):
        self.primary_handler = lambda req: sse("")
        self.assertEqual(await self.ask(), ("Secondary", 1))
        self.assertEqual(self.llm.last_failover_reason, "empty_response")
        self.primary_handler = lambda req: sse("Primary recovered")
        self.assertEqual(await self.ask(), ("Primary recovered", 0))

    async def test_partial_response_not_combined(self):
        self.primary_handler = lambda req: httpx.Response(200, text=(
            'data: {"choices":[{"delta":{"content":"Discard this partial"}}]}\n\n'
            'data: [DONE]\n\n'
        ))
        answer, attempts = await self.ask()
        self.assertEqual(answer, "Secondary")
        self.assertEqual(attempts, 1)
        self.assertEqual(self.llm.last_failover_reason, "incomplete_stream")

    async def test_timeout_reserves_time_and_cancels_primary(self):
        cancelled = asyncio.Event()
        async def slow(req):
            try:
                await asyncio.sleep(5)
            finally:
                cancelled.set()
        self.primary_handler = slow
        with patch.object(llm_service, "SETTINGS", replace(SETTINGS,
                llm_primary_attempt_ms=40, llm_fallback_reserve_ms=150)):
            started = time.perf_counter()
            self.assertEqual(await self.ask(budget=.8), ("Secondary", 1))
            self.assertLess(time.perf_counter()-started, .8)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(self.llm.last_failover_reason, "timeout")

    async def test_no_fallback_for_auth_bad_request_or_filter(self):
        for handler, kind in [
            (lambda req: httpx.Response(401), "authentication"),
            (lambda req: httpx.Response(400), "invalid_request"),
            (lambda req: sse("partial", "content_filter"), "content_filter"),
            (lambda req: httpx.Response(200, text='data: {"error":{"code":"content_policy_violation"}}\n\n'), "content_filter"),
            (lambda req: sse("partial", "length"), "token_limit"),
            (lambda req: httpx.Response(200, text='data: {"error":{"type":"unknown_rejection"}}\n\n'), "provider_stream_rejected"),
        ]:
            self.requests.clear()
            self.primary_handler = handler
            with self.subTest(kind=kind), self.assertRaises(LLMError) as exc:
                await self.ask()
            self.assertEqual(exc.exception.error_type, kind)
            self.assertEqual(self.routes(), ["primary"])

    async def test_secondary_auth_failure_disables_secondary_for_session(self):
        self.primary_handler = lambda req: sse("")
        self.groq_handler = lambda req: httpx.Response(401)
        with self.assertRaises(LLMError) as ctx:
            await self.ask()
        self.assertEqual(ctx.exception.error_type, "authentication")
        self.assertEqual(self.routes(), ["primary", "groq"])
        self.primary_handler = lambda req: sse("Primary recovered")
        self.assertEqual(await self.ask(), ("Primary recovered", 0))
        self.primary_handler = lambda req: sse("")
        with self.assertRaises(LLMError):
            await self.ask()
        self.assertEqual(self.routes(), ["primary", "groq", "primary", "primary"])

    async def test_both_rate_limited_no_request_storm(self):
        self.primary_handler = self.groq_handler = lambda req: httpx.Response(429, headers={"Retry-After":"30"})
        with self.assertRaises(LLMError):
            await self.ask()
        self.assertEqual(self.routes(), ["primary", "groq"])
        with self.assertRaises(LLMError) as ctx:
            await self.ask()
        self.assertEqual(ctx.exception.error_type, "providers_unavailable")
        self.assertEqual(self.routes(), ["primary", "groq"])

    async def test_no_route_after_deadline(self):
        with self.assertRaises(LLMError):
            await self.ask(budget=0.)
        self.assertEqual(self.requests, [])
        self.assertEqual(self.routes(), [])

    async def test_both_slow_share_deadline(self):
        async def slow(req):
            await asyncio.sleep(5)
        self.primary_handler = self.groq_handler = slow
        with patch.object(llm_service, "SETTINGS", replace(SETTINGS,
                llm_primary_attempt_ms=40, llm_fallback_reserve_ms=150)):
            started = time.perf_counter()
            with self.assertRaises(LLMError):
                await self.ask(budget=.5)
            self.assertLess(time.perf_counter()-started, .8)
        self.assertEqual(self.routes(), ["primary", "groq"])

    async def test_external_cancel_does_not_start_fallback(self):
        start = asyncio.Event()
        async def slow(req):
            start.set()
            await asyncio.Event().wait()
        self.primary_handler = slow
        task = asyncio.create_task(self.ask())
        await asyncio.wait_for(start.wait(), .5)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.routes(), ["primary"])

    async def test_opt_out_and_legacy_stream_never_use_groq(self):
        self.llm.fallback_enabled = False
        with self.assertRaises(RuntimeError):
            await self.ask()
        self.assertEqual(self.routes(), [])
        self.primary_handler = lambda req: httpx.Response(503)
        with self.assertRaises(LLMError):
            await self.llm.generate_response("Test")
        self.assertEqual(self.routes(), ["primary"])

    async def test_orchestrator_commits_fallback_once_and_reports_route(self):
        self.primary_handler = lambda req: httpx.Response(503)
        detector = MagicMock()
        detector.evaluate.return_value = SimpleNamespace(should_process=True, text="What is RAG?")
        detector.is_skip_response.return_value = False
        memory = MagicMock()
        memory.get_history.return_value = []
        memory.get_statistics.return_value = {}
        events = []
        with (patch("app.core.orchestrator.LLMService", return_value=self.llm),
              patch("app.core.orchestrator.QuestionDetector", return_value=detector),
              patch("app.core.orchestrator.ContextManager", return_value=memory)):
            orch = Orchestrator(on_event=events.append)
        await orch.start()
        try:
            orch.submit_turn("What is RAG?")
            await asyncio.wait_for(orch.turn_queue.join(), 1.)
            self.assertEqual(self.routes(), ["primary", "groq"])
            self.assertEqual(memory.add_turn.call_count, 1)
            self.assertEqual(memory.mark_answered.call_count, 1)
            self.assertEqual(memory.mark_answered.call_args.args[-1], "Secondary")
            result = events[-1]
            self.assertEqual(result["fallback_used"], True)
            self.assertEqual(result["llm_provider"], "groq")
            self.assertEqual(result["fallback_reason"], "provider_error")
        finally:
            await orch.stop()

    async def test_enable_requires_key_and_creates_isolated_client(self):
        service = LLMService.__new__(LLMService)
        service.fallback_enabled = False
        service._groq_client = None
        service.client = httpx.AsyncClient(headers={"Authorization": "Bearer primary-test"}, trust_env=False)
        try:
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaises(ValueError):
                    service.enable_groq_fallback()
            self.assertFalse(service.fallback_enabled)
            with (patch.dict("os.environ", {"GROQ_API_KEY": "secondary-test"}, clear=True),
                  patch.object(llm_service.Config, "LLM_TIMEOUT", 5, create=True)):
                service.enable_groq_fallback()
                self.assertTrue(service.fallback_enabled)
                self.assertEqual(service.client.headers["Authorization"], "Bearer primary-test")
                self.assertEqual(service._groq_client.headers["Authorization"], "Bearer secondary-test")
                first = service._groq_client
                service.enable_groq_fallback()
                self.assertIs(first, service._groq_client)
        finally:
            await service.close()

    async def test_session_enables_only_if_authorized(self):
        from app.core import live_session
        seen = []
        class Audio:
            def stop(self): pass
        class Orch:
            def __init__(self, on_event):
                self.latency = SimpleNamespace(summary=lambda: {})
                self.llm = SimpleNamespace(enable_groq_fallback=lambda: seen.append("groq"))
            async def start(self): pass
            async def stop(self): pass
            def submit_turn(self, *args): return True
        class Speech:
            def __init__(self, **kwargs): pass
            async def run(self): pass
        with (patch.object(live_session, "AudioCapture", Audio),
              patch.object(live_session, "Orchestrator", Orch),
              patch.object(live_session, "SpeechToText", Speech)):
            await LiveSession()._run()
            self.assertEqual(seen, [])
            approved = LiveSession()
            approved._allow_groq = True
            await approved._run()
            self.assertEqual(seen, ["groq"])

    async def test_snapshot_health(self):
        session = LiveSession()
        session._event({"type": "turn_queued", "turn_id": 1, "transcript": "test"})
        session._event({"type": "turn_result", "turn_id": 1, "outcome": "answered",
                        "fallback_used": True, "llm_provider": "groq", "llm_model": "mock"})
        snapshot = session.snapshot(heartbeat=False)
        self.assertEqual(snapshot["health"]["groq_answers"], 1)
        self.assertEqual(snapshot["health"]["groq_attempts"], 1)
        self.assertEqual(snapshot["turns"][0]["llm_provider"], "groq")


if __name__ == "__main__":
    unittest.main(verbosity=2)
