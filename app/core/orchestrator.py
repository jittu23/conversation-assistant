import asyncio
import logging
import time

from dataclasses import dataclass

from app.runtime_settings import SETTINGS
from app.core.contextual_interpretation import ContextualInterpreter
from app.core.context_manager import ContextManager
from app.core.question_detector import QuestionDetector
from app.core.llm_service import LLMService, LLMError
from app.core.latency_tracker import LatencyTracker, TurnTiming
from app.core.session_profile import build_question_input


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConversationTurn:

    turn_id: int
    transcript: str
    received_at: float
    timing: TurnTiming | None = None


class Orchestrator:

    RETRYABLE_ERRORS = {
        "empty_response",
        "reasoning_only",
        "incomplete_stream",
        "connection_error",
        "provider_error",
        "timeout",
        "stream_error",
    }

    def __init__(self, *, on_event=None):

        self.on_event = on_event
        self.llm = LLMService()
        self.contextual_interpreter = ContextualInterpreter()
        self.latency = LatencyTracker()
        self._last_attempt_started_at = None

        self.context = ContextManager(
            max_turns=SETTINGS.history_turns
        )

        self.detector = QuestionDetector()

        self.turn_queue = asyncio.Queue(
            maxsize=50
        )

        self.worker_task = None

        self.turn_counter = 0
        self.processed_turns = 0
        self.generated_answers = 0
        self.skipped_turns = 0
        self.failed_turns = 0
        self.dropped_turns = 0

        self.retry_attempts = 0
        self.recovered_turns = 0
        self.cancelled_turns = 0

        self.max_retries = SETTINGS.retry_count
        self.retry_delay = SETTINGS.retry_delay_ms / 1000
        self.response_budget = SETTINGS.answer_budget_ms / 1000

        self.running = False

    def set_recognition_terms(self, reviewed_terms):
        self.contextual_interpreter = ContextualInterpreter(
            reviewed_terms if SETTINGS.contextual_hints_enabled else (),
            budget_ms=SETTINGS.contextual_hint_budget_ms,
        )

    def _emit(self, event_type, **fields):
        if self.on_event is not None:
            try:
                self.on_event({"type": event_type, **fields})
            except Exception:
                logger.exception("Conversation event observer failed")

    async def start(self):

        if self.running:
            return

        self.running = True

        self.worker_task = asyncio.create_task(
            self.process_turns()
        )

        logger.info(
            "Advanced orchestrator started"
        )

    def submit_turn(
        self,
        transcript: str,
        timing: TurnTiming | None = None,
    ) -> bool:

        if not self.running:
            return False

        self.turn_counter += 1

        turn = ConversationTurn(
            turn_id=self.turn_counter,
            transcript=transcript,
            received_at=time.perf_counter(),
            timing=timing,
        )

        try:

            self.turn_queue.put_nowait(turn)
            self._emit(
                "turn_queued", turn_id=turn.turn_id,
                transcript=turn.transcript,
                source=timing.alignment_source if timing else "typed",
                flux_transcript=timing.flux_transcript if timing else None,
                nova_transcript=timing.nova_transcript if timing else None,
            )
            return True

        except asyncio.QueueFull:

            self.dropped_turns += 1

            logger.warning(
                "Conversation queue is full"
            )

            return False

    async def process_turns(self):

        while True:

            turn = await self.turn_queue.get()

            try:

                await self.process_turn(turn)

            except asyncio.CancelledError:

                raise

            except Exception:

                self.failed_turns += 1
                self._emit(
                    "turn_result", turn_id=turn.turn_id,
                    outcome="failed", response=None, latency_ms=None,
                )
                logger.exception(
                    "Unexpected turn processing failure"
                )

            finally:

                self.turn_queue.task_done()

    def get_remaining_budget(
        self,
        turn: ConversationTurn,
    ) -> float:

        elapsed = (
            time.perf_counter()
            - turn.received_at
        )

        return max(
            0.0,
            self.response_budget - elapsed,
        )

    def should_retry(
        self,
        error: LLMError,
        attempt: int,
        turn: ConversationTurn,
    ) -> bool:

        if attempt >= self.max_retries:
            return False

        if error.error_type not in self.RETRYABLE_ERRORS:
            return False

        # Avoid retrying immediately when the provider
        # explicitly requests a waiting period.

        if error.retry_after:
            return False

        remaining = self.get_remaining_budget(
            turn
        )

        if remaining <= self.retry_delay + 0.3:
            return False

        return True

    async def generate_with_recovery(
        self,
        question: str,
        history: list[dict],
        turn: ConversationTurn,
    ) -> tuple[str, int]:

        # Buffered failover owns the shared deadline and attempt limit.
        # Keep the legacy same-provider retry path for disabled/missing fallback.
        if getattr(self.llm, "fallback_enabled", False) is True:
            remaining = self.get_remaining_budget(turn)
            if remaining <= 0:
                self.llm.reset_metrics()
                raise LLMError("Response deadline exceeded", "deadline_exceeded")
            try:
                return await asyncio.wait_for(
                    self.llm.generate_with_failover(question, history, budget=remaining),
                    timeout=remaining,
                )
            except asyncio.TimeoutError as exc:
                raise LLMError("Response deadline exceeded", "deadline_exceeded") from exc
            finally:
                self._last_attempt_started_at = self.llm.last_attempt_started_at

        attempt = 0

        while True:

            remaining = self.get_remaining_budget(
                turn
            )

            if remaining <= 0:

                raise LLMError(
                    "Response deadline exceeded",
                    "deadline_exceeded",
                )

            try:

                self._last_attempt_started_at = time.perf_counter()
                response = await asyncio.wait_for(
                    self.llm.generate_response(
                        question=question,
                        history=history,
                    ),
                    timeout=remaining,
                )

                if self.llm.last_finish_reason != "stop":

                    raise LLMError(
                        "Incomplete response received",
                        "incomplete_stream",
                    )

                if not response.strip():

                    raise LLMError(
                        "Empty response received",
                        "empty_response",
                    )

                return response, attempt

            except asyncio.TimeoutError as error:

                raise LLMError(
                    "Response deadline exceeded",
                    "deadline_exceeded",
                ) from error

            except LLMError as error:

                if not self.should_retry(
                    error,
                    attempt,
                    turn,
                ):
                    raise

                attempt += 1

                self.retry_attempts += 1

                logger.warning(
                    "Retrying turn %s | Error: %s | Attempt: %s",
                    turn.turn_id,
                    error.error_type,
                    attempt,
                )

                await asyncio.sleep(
                    self.retry_delay
                )

    async def process_turn(
        self,
        turn: ConversationTurn,
    ):

        result = self.detector.evaluate(
            transcript=turn.transcript,
            turn_id=turn.turn_id,
        )

        if not result.should_process:

            self.skipped_turns += 1
            now = time.perf_counter()
            self.latency.observe(
                turn.timing, turn.received_at, now,
                None, now, "detector_skipped",
            )
            self._emit(
                "turn_result", turn_id=turn.turn_id,
                outcome="skipped", response=None, latency_ms=None,
            )
            return

        self.detector.mark_processed(
            turn.turn_id
        )

        self.processed_turns += 1
        self._emit(
            "turn_processing", turn_id=turn.turn_id,
            transcript=result.text,
        )

        processing_start = time.perf_counter()

        queue_delay = (
            processing_start
            - turn.received_at
        )

        # Store the transcript before calling the LLM.

        # Store the same evidence sent to the LLM. If models disagree,
        # keep both hypotheses in history rather than only Nova's choice.
        question_input = build_question_input(result.text, turn.timing)
        memory_turn_id = self.context.add_turn(
            question_input
        )

        # Exclude the current question because the
        # LLM service appends it separately.

        history = self.context.get_history(
            exclude_turn_id=memory_turn_id
        )

        # Keep only raw same-turn evidence in memory; advisory candidates
        # are transient and never leak into subsequent retrieval/history.
        if turn.timing is not None:
            hint_started = time.perf_counter()
            try:
                question_input, hints = self.contextual_interpreter.enrich(question_input)
                if hints:
                    hint_ms = (time.perf_counter() - hint_started) * 1000
                    self._emit("turn_interpretation", turn_id=turn.turn_id,
                               candidates=[h.as_data() for h in hints], elapsed_ms=hint_ms)
                    print(f"[CONTEXT HINTS] {len(hints)} candidate(s) | {hint_ms:.1f} ms", flush=True)
            except Exception:
                # Any local matcher failure must leave the raw question usable.
                logger.warning("Contextual hints unavailable; using original transcript evidence.")

        print(
            f"\n[SPEAKER] {result.text}",
            flush=True,
        )

        attempts = 0
        error_type = None
        outcome = "failed"
        response = None
        result_at = None
        model_first_at = None
        self._last_attempt_started_at = None

        try:

            response, attempts = (
                await self.generate_with_recovery(
                    question=question_input,
                    history=history,
                    turn=turn,
                )
            )

            # The LLM reports time to content for its successful last attempt.
            # Anchor that duration to the caller's request-start estimate.
            first_duration = self.llm.last_first_content_time
            if (
                self._last_attempt_started_at is not None
                and isinstance(first_duration, (int, float))
                and 0 <= first_duration <= time.perf_counter() - self._last_attempt_started_at
            ):
                model_first_at = self._last_attempt_started_at + first_duration

            if attempts > 0:

                self.recovered_turns += 1
                if getattr(self.llm, "fallback_enabled", False) is True:
                    self.retry_attempts += attempts

            if self.detector.is_skip_response(
                response
            ):

                self.context.mark_skipped(
                    memory_turn_id
                )

                self.skipped_turns += 1

                print(
                    "[SKIPPED] No response required.",
                    flush=True,
                )
                outcome = "skipped"
                result_at = time.perf_counter()

            else:

                self.context.mark_answered(
                    memory_turn_id,
                    response,
                )

                self.generated_answers += 1

                print(
                    f"\nAI: {response}",
                    flush=True,
                )
                outcome = "answered"
                result_at = time.perf_counter()

        except asyncio.CancelledError:

            error_type = "cancelled"
            self.context.mark_failed(
                memory_turn_id,
                "cancelled",
            )

            self.cancelled_turns += 1
            outcome = "cancelled"

            raise

        except LLMError as error:

            error_type = error.error_type
            self.context.mark_failed(
                memory_turn_id,
                error.error_type,
            )

            self.failed_turns += 1

            logger.error(
                "Turn %s failed | Error: %s | %s",
                turn.turn_id,
                error.error_type,
                str(error),
            )

            print(
                "[FAILED] Question preserved in memory.",
                flush=True,
            )

        except Exception:

            error_type = "unexpected_error"
            self.context.mark_failed(
                memory_turn_id,
                "unexpected_error",
            )

            self.failed_turns += 1

            logger.exception(
                "Unexpected error while generating answer"
            )

        finally:

            result_at = result_at if result_at is not None else time.perf_counter()
            total_time = result_at - turn.received_at
            sample = self.latency.observe(
                turn.timing, turn.received_at, processing_start,
                model_first_at, result_at, outcome,
            )

            self._emit(
                "turn_result", turn_id=turn.turn_id,
                outcome=outcome,
                response=response if outcome == "answered" else None,
                latency_ms=sample.speech_to_result_ms if sample else None,
                request_elapsed_ms=total_time * 1000,
                llm_provider=(getattr(self.llm, "last_provider", None)
                              if isinstance(getattr(self.llm, "last_provider", None), str) else None),
                llm_model=(getattr(self.llm, "last_model", None)
                           if isinstance(getattr(self.llm, "last_model", None), str) else None),
                fallback_used=getattr(self.llm, "last_fallback_used", False) is True,
                fallback_reason=(getattr(self.llm, "last_failover_reason", None)
                                 if isinstance(getattr(self.llm, "last_failover_reason", None), str) else None),
                error_type=error_type,
                retrieved_sources=(
                    list(getattr(self.llm, "last_retrieved_sources", []))
                    if outcome == "answered" else []
                ),
                retrieval_ms=(
                    getattr(self.llm, "last_retrieval_ms", None)
                    if outcome == "answered" else None
                ),
            )

            print("\n" + "-" * 60)

            print(
                f"Queue delay: {queue_delay:.3f} seconds"
            )

            if self.llm.last_first_content_time is not None:

                print(
                    "LLM first content (last attempt): "
                    f"{self.llm.last_first_content_time:.3f} seconds"
                )

            if self.llm.last_total_time is not None:

                print(
                    "LLM request time (last attempt): "
                    f"{self.llm.last_total_time:.3f} seconds"
                )

            print(
                f"Turn-to-result time: {total_time:.3f} seconds"
            )

            if sample is not None:
                print("\n[END-TO-END LATENCY]")
                print(self.latency.format_sample(sample), flush=True)

            print(
                "Stored exchanges:",
                self.context.get_turn_count(),
            )

            print(
                "Stored conversation events:",
                self.context.get_event_count(),
            )

            print(
                "Memory statistics:",
                self.context.get_statistics(),
            )

            print("-" * 60, flush=True)

    def get_statistics(self) -> dict:

        return {
            "submitted_turns": self.turn_counter,
            "processed_turns": self.processed_turns,
            "generated_answers": self.generated_answers,
            "skipped_turns": self.skipped_turns,
            "failed_turns": self.failed_turns,
            "dropped_turns": self.dropped_turns,
            "cancelled_turns": self.cancelled_turns,
            "retry_attempts": self.retry_attempts,
            "recovered_turns": self.recovered_turns,
            "pending_turns": self.turn_queue.qsize(),
            "stored_exchanges": self.context.get_turn_count(),
            "stored_events": self.context.get_event_count(),
            "memory_statistics": self.context.get_statistics(),
        }

    async def stop(self):

        self.running = False

        if self.worker_task is not None:

            self.worker_task.cancel()

            await asyncio.gather(
                self.worker_task,
                return_exceptions=True,
            )

            self.worker_task = None

        await self.llm.close()

        logger.info(
            "Advanced orchestrator stopped"
        )
