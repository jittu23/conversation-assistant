import json
import logging
import time
from pathlib import Path
from typing import AsyncIterator
from urllib.parse import quote

import httpx

from app.config import Config
from app.core.session_profile import SessionProfile
from app.core.knowledge_index import KnowledgeIndex, RAG_INSTRUCTIONS, reference_message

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

        self.reset_metrics()

        project_root = Path(__file__).resolve().parents[2]

        prompt_path = (
            project_root / "prompts" / "system_prompt.txt"
        )

        self.system_prompt = prompt_path.read_text(
            encoding="utf-8"
        ).strip()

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

        messages = [
            {
                "role": "system",
                "content": self.system_prompt + ("\n\n" + RAG_INSTRUCTIONS if retrieved or getattr(self, "knowledge_index", None) is not None else ""),
            }
        ]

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
            "temperature": 0.3,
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
    ) -> LLMError:

        if status_code == 429:

            error_type = "rate_limit"

        elif status_code in (401, 403):

            error_type = "authentication"

        elif status_code == 400:

            error_type = "invalid_request"

        elif status_code >= 500:

            error_type = "provider_error"

        else:

            error_type = "http_error"

        return LLMError(
            message=(
                f"{self.provider} API error "
                f"{status_code}: {error_type}"
            ),
            error_type=error_type,
            status_code=status_code,
            retry_after=retry_after,
        )

    async def stream_response(
        self,
        question: str,
        history: list[dict] | None = None,
    ) -> AsyncIterator[str]:

        self.reset_metrics()

        question = question.strip()

        if not question:
            return

        start_time = time.perf_counter()
        retrieved = ()
        index = getattr(self, "knowledge_index", None)
        if index is not None:
            try:
                retrieved = await index.retrieve(question, history)
                self.last_retrieved_sources = [r.metadata() for r in retrieved]
            except Exception:
                logger.warning("Knowledge retrieval unavailable; answering without excerpts.")
            finally:
                self.last_retrieval_ms = (time.perf_counter() - start_time) * 1000
        payload = self.build_payload(question, history, retrieved=retrieved)

        has_visible_content = False

        try:

            async with self.client.stream(
                "POST",
                self.url,
                params=self.params,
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

                    await response.aread()

                    raise self.classify_http_error(
                        response.status_code,
                        self.last_retry_after,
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

                        raise LLMError(
                            "Provider returned a streaming error",
                            "stream_error",
                        )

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

                    choice = choices[0]

                    finish_reason = choice.get(
                        "finish_reason"
                    )

                    if finish_reason:

                        self.last_finish_reason = (
                            finish_reason
                        )

                    delta = choice.get("delta") or {}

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

        except LLMError as error:

            self.last_error = error.error_type

            raise

        except httpx.TimeoutException as error:

            self.last_error = "timeout"

            raise LLMError(
                f"{self.provider} request timed out",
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

    def get_diagnostics(self) -> dict:

        return {
            "provider": self.provider,
            "model": self.model,
            "max_completion_tokens": self.max_tokens,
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

        await self.client.aclose()

        logger.info("LLM service closed")
