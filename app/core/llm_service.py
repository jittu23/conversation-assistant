import asyncio
import json
import logging
import time
from pathlib import Path
from contextlib import aclosing
from typing import AsyncIterator
from urllib.parse import quote

import httpx

from app.config import Config
from app.runtime_settings import SETTINGS
from app.core.answer_policy import ANSWER_POLICY_VERSION, compose_system_prompt
from app.core.contextual_interpretation import INTERPRETATION_INSTRUCTIONS
from app.core.session_profile import SessionProfile
from app.core.knowledge_index import KnowledgeIndex, RAG_INSTRUCTIONS, reference_message
from app.core.llm_failover import (
    GROQ_ENDPOINT, FAILOVER_ERRORS, COOLDOWN_ERRORS, groq_config, retry_after_seconds,
)

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):

    def __init__(
        self,
        message: str,
        error_type: str,
        status_code: int | None = None,
        retry_after: str | None = None,
    ):
        super().__init__(message)

        self.error_type = error_type
        self.status_code = status_code
        self.retry_after = retry_after


class LLMService:

    def __init__(self):

        self.provider = Config.LLM_PROVIDER
        self.session_profile = None
        self.knowledge_index = None
        self.fallback_enabled = False
        self._groq_client = None
        self._groq_model = None
        self._primary_blocked_until = 0.
        self._groq_blocked_until = 0.

        self.reset_metrics()

        project_root = Path(__file__).resolve().parents[2]

        prompt_path = (
            project_root / "prompts" / "system_prompt.txt"
        )

        self.base_system_prompt = prompt_path.read_text(
            encoding="utf-8"
        ).strip()
        self.answer_policy_version = (
            ANSWER_POLICY_VERSION if SETTINGS.answer_policy_enabled else None
        )
        self.system_prompt = compose_system_prompt(
            self.base_system_prompt, enabled=bool(SETTINGS.answer_policy_enabled),
        )

        if self.provider == "azure_openai":
            self._configure_azure()

        elif self.provider == "cerebras":
            self._configure_cerebras()

        else:
            raise ValueError(
                f"Unsupported LLM provider: {self.provider}"
            )

        self.client = httpx.AsyncClient(
            headers=self.headers,
            timeout=Config.LLM_TIMEOUT,
            limits=httpx.Limits(
                max_connections=10,
                max_keepalive_connections=5,
                keepalive_expiry=60.0,
            ),
        )

        logger.info(
            "LLM initialized | Provider: %s | Model: %s",
            self.provider,
            self.model,
        )

        logger.info(
            "Maximum completion tokens: %s",
            self.max_tokens,
        )

    def reset_metrics(self):

        self.last_first_content_time = None
        self.last_total_time = None
        self.last_finish_reason = None

        self.last_usage = {}
        self.last_error = None
        self.last_status_code = None
        self.last_request_id = None
        self.last_retry_after = None

        self.last_content_chunks = 0
        self.last_content_characters = 0

        self.last_reasoning_chunks = 0
        self.last_reasoning_characters = 0
        self.last_retrieved_sources = []
        self.last_retrieval_ms = None
        self.last_provider = None
        self.last_model = None
        self.last_max_tokens = None
        self.last_attempt_started_at = None
        self.last_fallback_used = False
        self.last_failover_reason = None

    def enable_groq_fallback(self):
        """Only call after the user explicitly authorizes this extra provider."""
        if self.fallback_enabled:
            return
        key, model = groq_config()
        self._groq_client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            timeout=Config.LLM_TIMEOUT,
            limits=httpx.Limits(max_connections=2, max_keepalive_connections=1, keepalive_expiry=60.),
        )
        self._groq_model = model
        self.fallback_enabled = True
        logger.info("Optional Groq fallback enabled | Model: %s", model)

    def _configure_cerebras(self):

        if not Config.CEREBRAS_API_KEY:
            raise ValueError(
                "Cerebras API key is missing"
            )

        self.model = Config.CEREBRAS_MODEL

        self.max_tokens = (
            Config.CEREBRAS_MAX_TOKENS
        )

        self.url = (
            f"{Config.CEREBRAS_BASE_URL}"
            "/chat/completions"
        )

        self.params = {}

        self.headers = {
            "Authorization": (
                f"Bearer {Config.CEREBRAS_API_KEY}"
            ),
            "Content-Type": "application/json",
        }

    def _configure_azure(self):

        if not Config.AZURE_OPENAI_API_KEY:
            raise ValueError(
                "Azure OpenAI API key is missing"
            )

        if not Config.AZURE_OPENAI_ENDPOINT:
            raise ValueError(
                "Azure OpenAI endpoint is missing"
            )

        self.model = (
            Config.AZURE_OPENAI_DEPLOYMENT
        )

        self.max_tokens = (
            Config.AZURE_OPENAI_MAX_TOKENS
        )

        deployment = quote(
            self.model,
            safe="",
        )

        self.url = (
            f"{Config.AZURE_OPENAI_ENDPOINT}"
            f"/openai/deployments/{deployment}"
            "/chat/completions"
        )

        self.params = {
            "api-version": (
                Config.AZURE_OPENAI_API_VERSION
            )
        }

        self.headers = {
            "api-key": Config.AZURE_OPENAI_API_KEY,
            "Content-Type": "application/json",
        }

    def set_session_profile(self, profile: SessionProfile | None):
        """Attach a validated immutable session profile; no extra LLM call."""
        self.session_profile = profile

    def set_knowledge_index(self, index: KnowledgeIndex | None):
        self.knowledge_index = index

    def build_messages(
        self,
        question: str,
        history: list[dict] | None = None,
        *, retrieved=(),
    ) -> list[dict]:

        system = self.system_prompt + ("\n\n" + RAG_INSTRUCTIONS if retrieved or getattr(self, "knowledge_index", None) is not None else "")
        # Add the short interpretation contract only when an advisory
        # candidate envelope is present. Treat its contents as user data.
        try:
            envelope = json.loads(question) if question.startswith("{") else None
        except ValueError:
            envelope = None
        if (isinstance(envelope, dict) and
                envelope.get("type") == "speech_recognition_alternatives" and
                envelope.get("contextual_candidates")):
            system += "\n\n" + INTERPRETATION_INSTRUCTIONS
        messages = [{"role": "system", "content": system}]

        profile = getattr(self, "session_profile", None)
        if profile is not None:
            reference = profile.reference_message()
            if reference is not None:
                messages.append(reference)

        if history:
            messages.extend(history)

        knowledge = reference_message(retrieved)
        if knowledge is not None:
            messages.append(knowledge)

        messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        return messages

    def build_payload(
        self,
        question: str,
        history: list[dict] | None = None,
        *, retrieved=(),
    ) -> dict:

        payload = {
            "messages": self.build_messages(
                question,
                history,
                retrieved=retrieved,
            ),
            "stream": True,
            "temperature": SETTINGS.llm_temperature,
        }

        if self.provider == "azure_openai":

            payload["max_tokens"] = (
                self.max_tokens
            )

        elif self.provider == "cerebras":

            payload["model"] = self.model

            payload["max_completion_tokens"] = (
                self.max_tokens
            )

        return payload

    def classify_http_error(
        self,
        status_code: int,
        retry_after: str | None = None,
        *, provider=None,
    ) -> LLMError:

        if status_code == 429:

            error_type = "rate_limit"

        elif status_code in (401, 403):

            error_type = "authentication"

        elif status_code == 408:

            error_type = "timeout"

        elif status_code == 400:

            error_type = "invalid_request"

        elif status_code >= 500:

            error_type = "provider_error"

        else:

            error_type = "http_error"

        return LLMError(
            message=(
                f"{provider or self.provider} API error "
                f"{status_code}: {error_type}"
            ),
            error_type=error_type,
            status_code=status_code,
            retry_after=retry_after,
        )

    async def _prepare_payload(self, question, history):
        retrieved = ()
        index = getattr(self, "knowledge_index", None)
        if index is not None:
            started = time.perf_counter()
            try:
                retrieved = await index.retrieve(question, history)
                self.last_retrieved_sources = [r.metadata() for r in retrieved]
            except Exception:
                logger.warning("Knowledge retrieval unavailable; answering without excerpts.")
            finally:
                self.last_retrieval_ms = (time.perf_counter() - started) * 1000
        return self.build_payload(question, history, retrieved=retrieved)

    async def stream_response(
        self,
        question: str,
        history: list[dict] | None = None,
    ) -> AsyncIterator[str]:
        """Primary-only streaming; never append another provider to emitted text."""
        self.reset_metrics()
        question = question.strip()
        if not question:
            return
        start_time = time.perf_counter()
        payload = await self._prepare_payload(question, history)
        async with aclosing(self._stream_payload(
            payload, client=self.client, url=self.url, params=self.params,
            provider=self.provider, model=self.model, max_tokens=self.max_tokens,
            start_time=start_time,
        )) as stream:
            async for token in stream:
                yield token

    async def _stream_payload(
        self, payload, *, client, url, params, provider, model, max_tokens, start_time
    ) -> AsyncIterator[str]:
        self.last_provider = provider
        self.last_model = model
        self.last_max_tokens = max_tokens
        self.last_attempt_started_at = start_time
        has_visible_content = False

        try:

            async with client.stream(
                "POST",
                url,
                params=params,
                json=payload,
            ) as response:

                self.last_status_code = (
                    response.status_code
                )

                self.last_request_id = (
                    response.headers.get(
                        "x-request-id"
                    )
                    or response.headers.get(
                        "request-id"
                    )
                )

                self.last_retry_after = (
                    response.headers.get(
                        "retry-after"
                    )
                )

                if response.status_code != 200:
                    # Headers already carry the retry advice. Do not wait
                    # for an error body and consume the fallback budget.
                    raise self.classify_http_error(
                        response.status_code,
                        self.last_retry_after, provider=provider,
                    )

                async for line in response.aiter_lines():

                    if not line.startswith("data:"):
                        continue

                    raw_data = line[5:].strip()

                    if raw_data == "[DONE]":
                        break

                    if not raw_data:
                        continue

                    try:

                        data = json.loads(raw_data)

                    except json.JSONDecodeError as error:

                        raise LLMError(
                            "Invalid JSON received in stream",
                            "invalid_stream",
                        ) from error

                    if not isinstance(data, dict):

                        raise LLMError(
                            "Unexpected streaming data format",
                            "invalid_stream",
                        )

                    if data.get("error"):
                        # Only recognized operational errors are eligible
                        # for failover. Never route around explicit filtering,
                        # authentication or an unclassified provider rejection.
                        details = data["error"]
                        code = str(details.get("code") or "").lower() if isinstance(details, dict) else ""
                        kind = str(details.get("type") or "").lower() if isinstance(details, dict) else ""
                        codes = {code, kind}
                        if codes & {"rate_limit", "rate_limit_exceeded", "too_many_requests_error", "request_quota_exceeded"}:
                            error_type = "rate_limit"
                        elif codes & {"server_error", "provider_error", "service_unavailable", "overloaded_error", "internal_server_error"}:
                            error_type = "provider_error"
                        elif any(x in value for value in codes for x in ("content_filter", "content_policy", "safety", "moderation")):
                            error_type = "content_filter"
                        else:
                            error_type = "provider_stream_rejected"
                        raise LLMError("Provider returned a streaming error", error_type,
                                       retry_after=self.last_retry_after)

                    # Capture token usage when supplied
                    # by the provider.

                    usage = data.get("usage")

                    if isinstance(usage, dict):

                        self.last_usage.update(
                            usage
                        )

                    choices = data.get("choices") or []

                    if not choices:
                        continue
                    if not isinstance(choices, list) or not isinstance(choices[0], dict):
                        raise LLMError("Invalid choices in streaming response", "invalid_stream")
                    choice = choices[0]

                    finish_reason = choice.get(
                        "finish_reason"
                    )

                    if finish_reason:

                        self.last_finish_reason = (
                            finish_reason
                        )

                    if finish_reason == "content_filter":
                        raise LLMError("Response stopped by content filtering", "content_filter")
                    delta = choice.get("delta") or {}
                    if not isinstance(delta, dict):
                        raise LLMError("Invalid delta in streaming response", "invalid_stream")

                    # Track reasoning metadata only.
                    # Do not store or display reasoning text.

                    reasoning = (
                        delta.get("reasoning")
                        or delta.get("reasoning_content")
                    )

                    if (
                        isinstance(reasoning, str)
                        and reasoning
                    ):

                        self.last_reasoning_chunks += 1

                        self.last_reasoning_characters += (
                            len(reasoning)
                        )

                    # Extract the visible answer.

                    content = delta.get("content")

                    if (
                        not isinstance(content, str)
                        or not content
                    ):
                        continue

                    self.last_content_chunks += 1

                    self.last_content_characters += (
                        len(content)
                    )

                    if content.strip():

                        has_visible_content = True

                        if self.last_first_content_time is None:

                            self.last_first_content_time = (
                                time.perf_counter()
                                - start_time
                            )

                    yield content

            # Validate the completed response.

            if self.last_finish_reason == "length":

                raise LLMError(
                    "Completion token limit reached",
                    "token_limit",
                )

            if self.last_finish_reason == "content_filter":

                raise LLMError(
                    "Response stopped by content filtering",
                    "content_filter",
                )

            if self.last_finish_reason != "stop":

                raise LLMError(
                    (
                        "Unexpected finish reason: "
                        f"{self.last_finish_reason}"
                    ),
                    "incomplete_stream",
                )

            if not has_visible_content:

                if self.last_reasoning_chunks > 0:

                    raise LLMError(
                        "Reasoning received without visible answer",
                        "reasoning_only",
                    )

                raise LLMError(
                    "No answer content received",
                    "empty_response",
                )

        except asyncio.CancelledError:
            self.last_error = "cancelled"
            raise

        except LLMError as error:

            self.last_error = error.error_type

            raise

        except httpx.TimeoutException as error:

            self.last_error = "timeout"

            raise LLMError(
                f"{provider} request timed out",
                "timeout",
            ) from error

        except httpx.RequestError as error:

            self.last_error = "connection_error"

            raise LLMError(
                "LLM connection failed",
                "connection_error",
            ) from error

        finally:

            self.last_total_time = (
                time.perf_counter() - start_time
            )

            self.log_diagnostics()

    async def generate_response(
        self,
        question: str,
        history: list[dict] | None = None,
    ) -> str:

        response_parts = []

        async for token in self.stream_response(
            question,
            history,
        ):

            response_parts.append(token)

        return "".join(response_parts).strip()

    async def _buffered_attempt(self, payload, *, fallback, budget):
        # Reset the transport metrics only, keeping one retrieval result and
        # logical-turn route metadata for both provider attempts.
        refs, retrieval_ms = self.last_retrieved_sources, self.last_retrieval_ms
        reason = self.last_failover_reason
        self.reset_metrics()
        self.last_retrieved_sources, self.last_retrieval_ms = refs, retrieval_ms
        self.last_failover_reason = reason
        self.last_fallback_used = fallback
        if fallback:
            route_payload = {
                "messages": payload["messages"], "stream": True,
                "temperature": payload["temperature"],
                "model": self._groq_model,
                "max_completion_tokens": SETTINGS.groq_max_tokens,
            }
            if self._groq_model in ("openai/gpt-oss-20b", "openai/gpt-oss-120b"):
                route_payload["reasoning_effort"] = "low"
            client, url, params = self._groq_client, GROQ_ENDPOINT, {}
            provider, model, tokens = "groq", self._groq_model, SETTINGS.groq_max_tokens
        else:
            route_payload = payload
            client, url, params = self.client, self.url, self.params
            provider, model, tokens = self.provider, self.model, self.max_tokens

        async def collect():
            # Never show or store a partial failed response. No concatenation
            # between providers; only the completed answer goes to memory.
            start = time.perf_counter()
            async with aclosing(self._stream_payload(
                route_payload, client=client, url=url, params=params,
                provider=provider, model=model, max_tokens=tokens, start_time=start,
            )) as stream:
                return "".join([token async for token in stream]).strip()
        try:
            return await asyncio.wait_for(collect(), timeout=budget)
        except asyncio.TimeoutError as exc:
            self.last_error = "timeout"
            raise LLMError(f"{provider} attempt exceeded its time budget", "timeout") from exc

    def _record_cooldown(self, error, *, fallback):
        # Respect a provider's Retry-After; while it is cooling down, avoid
        # repeated calls that would only waste the user's latency budget.
        if error.error_type in COOLDOWN_ERRORS:
            duration = max(SETTINGS.llm_provider_cooldown_ms / 1000,
                           retry_after_seconds(error.retry_after))
        elif error.retry_after and error.error_type in FAILOVER_ERRORS:
            duration = retry_after_seconds(error.retry_after)
        elif fallback and error.error_type in ("authentication", "invalid_request", "http_error"):
            # A misconfigured optional provider is disabled for this session.
            duration = float("inf")
        else:
            return
        attr = "_groq_blocked_until" if fallback else "_primary_blocked_until"
        setattr(self, attr, max(getattr(self, attr), time.perf_counter() + duration))

    async def generate_with_failover(self, question, history, *, budget):
        """At most two sequential attempts with ONE total post-submission budget.

        Called exclusively for buffered answers after per-session authorization.
        The primary-only streaming path remains untouched for legacy callers.
        """
        if not self.fallback_enabled:
            raise RuntimeError("Groq fallback has not been authorized")
        self.reset_metrics()
        deadline = time.perf_counter() + budget
        question = question.strip()
        if not question:
            raise LLMError("Empty question", "invalid_request")
        try:
            payload = await asyncio.wait_for(
                self._prepare_payload(question, history), timeout=max(0., budget),
            )
        except asyncio.TimeoutError as exc:
            raise LLMError("Response deadline exceeded during preparation", "deadline_exceeded") from exc

        def remaining():
            return max(0., deadline - time.perf_counter())

        def ready(fallback):
            return time.perf_counter() >= (
                self._groq_blocked_until if fallback else self._primary_blocked_until
            )
        if remaining() <= 0:
            raise LLMError("Response deadline exceeded", "deadline_exceeded")

        attempts = 0
        if ready(False):
            available = remaining()
            reserve = SETTINGS.llm_fallback_reserve_ms / 1000
            # Do not shorten healthy primary generation unless there is
            # enough remaining time for meaningful work on both providers.
            limit = available
            if ready(True) and available >= reserve + .25:
                limit = min(available - reserve, SETTINGS.llm_primary_attempt_ms / 1000)
            try:
                return await self._buffered_attempt(payload, fallback=False, budget=limit), 0
            except LLMError as error:
                if error.error_type not in FAILOVER_ERRORS:
                    raise
                self._record_cooldown(error, fallback=False)
                if not ready(True):
                    raise
                if remaining() < .15:
                    raise LLMError("Insufficient time for a secondary attempt", "deadline_exceeded") from error
                self.last_failover_reason = error.error_type
                attempts = 1
        else:
            if not ready(True):
                raise LLMError("Both providers are cooling down or unavailable", "providers_unavailable")
            self.last_failover_reason = "primary_cooldown"

        available = remaining()
        if available < .15:
            raise LLMError("Insufficient time for Groq fallback", "deadline_exceeded")
        logger.warning("Using authorized Groq fallback | Reason: %s", self.last_failover_reason)
        try:
            return await self._buffered_attempt(payload, fallback=True, budget=available), attempts
        except LLMError as error:
            self._record_cooldown(error, fallback=True)
            raise

    def get_diagnostics(self) -> dict:

        return {
            "provider": self.last_provider or self.provider,
            "model": self.last_model or self.model,
            "max_completion_tokens": self.last_max_tokens or self.max_tokens,
            "fallback_used": self.last_fallback_used,
            "fallback_reason": self.last_failover_reason,
            "status_code": self.last_status_code,
            "request_id": self.last_request_id,
            "retry_after": self.last_retry_after,
            "finish_reason": self.last_finish_reason,
            "first_content_time": self.last_first_content_time,
            "total_time": self.last_total_time,
            "content_chunks": self.last_content_chunks,
            "content_characters": self.last_content_characters,
            "reasoning_chunks": self.last_reasoning_chunks,
            "reasoning_characters": self.last_reasoning_characters,
            "usage": self.last_usage.copy(),
            "error_type": self.last_error,
            "retrieval_ms": self.last_retrieval_ms,
            "retrieved_passages": len(self.last_retrieved_sources),
        }

    def log_diagnostics(self):

        diagnostics = self.get_diagnostics()

        log_method = (
            logger.warning
            if self.last_error
            else logger.info
        )

        log_method(
            "LLM diagnostics | %s",
            json.dumps(diagnostics),
        )

    async def close(self):

        try:
            await self.client.aclose()
        finally:
            if getattr(self, "_groq_client", None) is not None:
                await self._groq_client.aclose()

        logger.info("LLM service closed")
