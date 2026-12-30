"""Offline Phase 24.1 checks (no provider calls, audio, keys, or model downloads)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

from app.core import llm_service
from app.core.answer_policy import ANSWER_POLICY, ANSWER_POLICY_VERSION, compose_system_prompt
from app.core.llm_service import LLMService, LLMError
from app.core.knowledge_index import KnowledgeDocument, KnowledgeIndex, RAG_INSTRUCTIONS
from app.core.contextual_interpretation import INTERPRETATION_INSTRUCTIONS
from app.core.session_profile import SessionProfile
from app.runtime_settings import RuntimeSettings, load_settings
from tests.answer_eval_common import load_fixtures, digest
from tests.evaluate_answers import evaluate


BASE = "Custom user system prompt. For acknowledgements return exactly [NO_RESPONSE]."
FAKE_CONFIG = SimpleNamespace(
    LLM_PROVIDER="cerebras", CEREBRAS_API_KEY="offline-test-only",
    CEREBRAS_MODEL="mock-primary", CEREBRAS_MAX_TOKENS=4096,
    CEREBRAS_BASE_URL="https://example.test/v1", LLM_TIMEOUT=5,
)


def sse(answer):
    return httpx.Response(200, text="data: " + json.dumps({
        "choices": [{"delta": {"content": answer}, "finish_reason": "stop"}],
    }) + "\n\ndata: [DONE]\n\n")


class PolicyTests(unittest.TestCase):
    def test_default_calibration_and_opt_out(self):
        self.assertEqual(load_settings({}), RuntimeSettings())
        cfg = load_settings({})
        self.assertEqual(cfg.answer_policy_enabled, 1)
        self.assertEqual(cfg.llm_primary_attempt_ms, 1700)
        self.assertEqual(cfg.llm_fallback_reserve_ms, 800)
        self.assertEqual(cfg.answer_budget_ms, 3000)
        old = load_settings({"CA_ANSWER_POLICY_ENABLED": "0",
                             "CA_LLM_PRIMARY_ATTEMPT_MS": "1200"})
        self.assertEqual(old.answer_policy_enabled, 0)
        self.assertEqual(old.llm_primary_attempt_ms, 1200)

    def test_invalid_overrides_rejected(self):
        for env in (
            {"CA_ANSWER_POLICY_ENABLED": "2"},
            {"CA_ANSWER_POLICY_ENABLED": "false"},
            {"CA_LLM_PRIMARY_ATTEMPT_MS": "0"},
        ):
            with self.subTest(env=env), self.assertRaises(ValueError):
                load_settings(env)

    def test_composition_stable_and_preserves_custom_instructions(self):
        result = compose_system_prompt(BASE)
        self.assertEqual(result, BASE + "\n\n" + ANSWER_POLICY)
        self.assertEqual(compose_system_prompt(result), result)
        self.assertEqual(compose_system_prompt(BASE, enabled=False), BASE)
        self.assertLess(len(ANSWER_POLICY), 3000)

    def test_general_guidance_without_pilot_answers(self):
        # This checks the policy content and prevents obvious fixture leakage.
        # It is NOT a claim about model compliance, speed, or correctness.
        for required in ("complexity", "authorization", "observability",
                         "no-response signal", "hypothetical", "previous AI answer",
                         "undocumented motives", "explicit corrections"):
            self.assertIn(required, ANSWER_POLICY)
        for fixture_term in ("OrchidDesk", "CopperKite", "RiverRelay", "Two Sum",
                             "technical-01", "120 labelled", "0.83"):
            self.assertNotIn(fixture_term, ANSWER_POLICY)


class IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.services = []
        self.requests = []
        self.primary_status = 200
        self.answer = "Offline synthetic answer."

    async def asyncTearDown(self):
        for service in self.services:
            await service.close()

    async def service(self, enabled=True):
        cfg = load_settings({"CA_ANSWER_POLICY_ENABLED": str(int(enabled))})
        def handler(request):
            self.requests.append(("primary", json.loads(request.content)))
            return sse(self.answer) if self.primary_status == 200 else httpx.Response(self.primary_status)
        def secondary(request):
            self.requests.append(("groq", json.loads(request.content)))
            return sse(self.answer)

        # Actual __init__: exercise prompt loading and composition with
        # test-only configuration and a mock transport from the start.
        # Ignore host proxy configuration for strictly offline tests.
        real_client = httpx.AsyncClient
        def offline_client(*args, **kwargs):
            return real_client(*args, **kwargs, transport=httpx.MockTransport(handler), trust_env=False)

        with (patch.object(llm_service, "Config", FAKE_CONFIG),
              patch.object(llm_service, "SETTINGS", cfg),
              patch.object(llm_service.Path, "read_text", return_value=BASE),
              patch.object(llm_service.httpx, "AsyncClient", side_effect=offline_client)):
            service = LLMService()
        self.services.append(service)
        service._groq_client = real_client(transport=httpx.MockTransport(secondary), trust_env=False)
        service._groq_model = "openai/gpt-oss-120b"
        return service

    async def test_init_composes_on_startup_without_network_requests(self):
        service = await self.service()
        self.assertEqual(service.base_system_prompt, BASE)
        self.assertEqual(service.answer_policy_version, ANSWER_POLICY_VERSION)
        self.assertEqual(service.system_prompt, compose_system_prompt(BASE))
        self.assertEqual(self.requests, [])
        a = service.build_messages("How would you debug this?")
        b = service.build_messages("What is a queue?")
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[0]["content"].count(ANSWER_POLICY), 1)

    async def test_opt_out_restores_original_prompt(self):
        service = await self.service(enabled=False)
        self.assertIsNone(service.answer_policy_version)
        self.assertEqual(service.system_prompt, BASE)
        self.assertEqual(service.build_messages("Question")[0]["content"], BASE)

    async def test_one_primary_call_without_response_rewriting(self):
        service = await self.service()
        # Model returns the app's existing literal marker; do not post-process it.
        self.answer = "[NO_RESPONSE]"
        response = await service.generate_response("Okay, understood.")
        self.assertEqual(response, self.answer)
        self.assertEqual([p for p,_ in self.requests], ["primary"])
        self.assertIn(ANSWER_POLICY, self.requests[0][1]["messages"][0]["content"])
        self.assertEqual(self.requests[0][1]["messages"][-1]["content"], "Okay, understood.")

    async def test_rag_and_alternatives_keep_same_prepared_messages_on_failover(self):
        service = await self.service()
        service.fallback_enabled = True
        service.set_session_profile(SessionProfile(project_details="Candidate built a queue."))
        index = KnowledgeIndex([KnowledgeDocument("notes.txt", "The queue stores tasks.")])
        index.retrieve = AsyncMock(wraps=index.retrieve)
        service.set_knowledge_index(index)
        self.primary_status = 503
        q = json.dumps({"type": "speech_recognition_alternatives",
                        "selected_transcript": "Explain Q",
                        "flux_transcript": "Explain queue",
                        "nova_transcript": "Explain Q",
                        "contextual_candidates": [{"term": "queue"}]})
        result, retries = await service.generate_with_failover(q, [], budget=3.)
        self.assertEqual((result, retries), (self.answer, 1))
        self.assertEqual([p for p,_ in self.requests], ["primary", "groq"])
        self.assertEqual(index.retrieve.await_count, 1)
        messages = self.requests[0][1]["messages"]
        self.assertEqual(messages, self.requests[1][1]["messages"])
        self.assertIn(ANSWER_POLICY, messages[0]["content"])
        self.assertIn(RAG_INSTRUCTIONS, messages[0]["content"])
        self.assertIn(INTERPRETATION_INSTRUCTIONS, messages[0]["content"])
        self.assertEqual(messages[-1]["content"], q)
        self.assertEqual(len([m for m in messages if m["role"] == "system"]), 1)

    async def test_evaluation_records_effective_and_original_hash(self):
        service = await self.service()
        data, context = load_fixtures()
        with tempfile.TemporaryDirectory() as temp:
            result = await evaluate(service, data["cases"][:1], ["cerebras"],
                                    context, out=Path(temp), budget_ms=3000, delay=0.)
        metadata = result["metadata"]
        self.assertEqual(metadata["base_system_prompt_sha256"], digest(BASE))
        self.assertEqual(metadata["system_prompt_sha256"], digest(service.system_prompt))
        self.assertEqual(metadata["answer_policy_version"], ANSWER_POLICY_VERSION)
        self.assertNotEqual(metadata["system_prompt_sha256"], metadata["base_system_prompt_sha256"])
        self.assertEqual(len(self.requests), 1)


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    """Deterministic budget arithmetic through the unchanged failover dispatcher.

    The mock clock/attempt simulates elapsed service time; actual async
    cancellation and HTTP behavior are covered in test_llm_failover.
    """
    def service(self):
        llm = LLMService.__new__(LLMService)
        llm.fallback_enabled = True
        llm._primary_blocked_until = llm._groq_blocked_until = 0.
        llm._prepare_payload = AsyncMock(return_value={"messages": []})
        return llm

    async def test_1230_ms_response_keeps_primary_with_new_budget(self):
        llm = self.service()
        clock = [100.]
        calls = []

        async def attempt(payload, *, fallback, budget):
            calls.append((fallback, budget))
            if budget < 1.230:
                clock[0] += budget
                raise LLMError("Mock attempt timeout", "timeout")
            clock[0] += 1.230
            return "Primary answer"

        llm._buffered_attempt = attempt
        with (patch.object(llm_service, "SETTINGS", load_settings({})),
              patch.object(llm_service.time, "perf_counter", side_effect=lambda: clock[0])):
            result = await llm.generate_with_failover("Question", [], budget=3.)
        self.assertEqual(result, ("Primary answer", 0))
        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0][0])
        self.assertAlmostEqual(calls[0][1], 1.7)

    async def test_primary_timeout_does_not_extend_total_budget(self):
        llm = self.service()
        clock = [100.]
        calls = []

        async def prepare(*args):
            clock[0] += .15
            return {"messages": []}

        async def attempt(payload, *, fallback, budget):
            calls.append((fallback, budget))
            if not fallback:
                clock[0] += budget
                raise LLMError("Mock attempt timeout", "timeout")
            clock[0] += .75
            return "Secondary answer"

        llm._prepare_payload = prepare
        llm._buffered_attempt = attempt
        with (patch.object(llm_service, "SETTINGS", load_settings({})),
              patch.object(llm_service.time, "perf_counter", side_effect=lambda: clock[0])):
            result = await llm.generate_with_failover("Question", [], budget=3.)
        self.assertEqual(result, ("Secondary answer", 1))
        self.assertEqual([f for f,_ in calls], [False, True])
        self.assertAlmostEqual(calls[0][1], 1.7)
        self.assertAlmostEqual(calls[1][1], 1.15)
        self.assertLessEqual(clock[0] - 100., 3.)
        self.assertEqual(llm.last_failover_reason, "timeout")

    async def test_short_budget_still_reserves_secondary_window(self):
        llm = self.service()
        llm._buffered_attempt = AsyncMock(return_value="Primary answer")
        with (patch.object(llm_service, "SETTINGS", load_settings({})),
              patch.object(llm_service.time, "perf_counter", return_value=100.)):
            await llm.generate_with_failover("Question", [], budget=2.)
        self.assertAlmostEqual(llm._buffered_attempt.call_args.kwargs["budget"], 1.2)

    async def test_explicit_old_primary_timeout_is_respected(self):
        llm = self.service()
        llm._buffered_attempt = AsyncMock(return_value="Primary answer")
        with (patch.object(llm_service, "SETTINGS", load_settings({"CA_LLM_PRIMARY_ATTEMPT_MS":"1200"})),
              patch.object(llm_service.time, "perf_counter", return_value=100.)):
            await llm.generate_with_failover("Question", [], budget=3.)
        self.assertAlmostEqual(llm._buffered_attempt.call_args.kwargs["budget"], 1.2)

    async def test_no_artificial_cap_when_secondary_cooling_down(self):
        llm = self.service()
        llm._groq_blocked_until = 110.
        llm._buffered_attempt = AsyncMock(return_value="Primary answer")
        with (patch.object(llm_service, "SETTINGS", load_settings({})),
              patch.object(llm_service.time, "perf_counter", return_value=100.)):
            await llm.generate_with_failover("Question", [], budget=3.)
        self.assertAlmostEqual(llm._buffered_attempt.call_args.kwargs["budget"], 3.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
