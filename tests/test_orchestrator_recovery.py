
import asyncio
import logging

from app.core.orchestrator import Orchestrator
from app.core.llm_service import LLMError


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


class MockLLM:

    def __init__(self, responses):

        self.responses = list(responses)
        self.requests = []

        self.last_finish_reason = None
        self.last_first_content_time = None
        self.last_total_time = None

        self.closed = False

    async def generate_response(
        self,
        question,
        history=None,
    ):

        self.requests.append(
            {
                "question": question,
                "history": [
                    message.copy()
                    for message in (history or [])
                ],
            }
        )

        self.last_finish_reason = None
        self.last_first_content_time = None
        self.last_total_time = None

        await asyncio.sleep(0.05)

        self.last_total_time = 0.05

        if not self.responses:

            raise AssertionError(
                "Unexpected additional LLM request"
            )

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        self.last_finish_reason = "stop"
        self.last_first_content_time = 0.05

        return response

    async def close(self):

        self.closed = True


async def create_orchestrator(responses):

    orchestrator = Orchestrator()

    # Close the real API client.
    await orchestrator.llm.close()

    # Replace it with our simulated LLM.
    orchestrator.llm = MockLLM(responses)

    await orchestrator.start()

    return orchestrator


async def submit_and_wait(
    orchestrator,
    transcript,
):

    accepted = orchestrator.submit_turn(
        transcript
    )

    assert accepted is True

    await asyncio.wait_for(
        orchestrator.turn_queue.join(),
        timeout=5.0,
    )


async def test_successful_recovery():

    print("\nTEST 1: Successful automatic recovery")

    orchestrator = await create_orchestrator(
        [
            LLMError(
                "No answer content received",
                "empty_response",
            ),
            "RAG combines retrieval and generation.",
        ]
    )

    try:

        await submit_and_wait(
            orchestrator,
            "What is RAG?",
        )

        stats = orchestrator.get_statistics()

        assert stats["retry_attempts"] == 1
        assert stats["recovered_turns"] == 1
        assert stats["generated_answers"] == 1
        assert stats["failed_turns"] == 0
        assert stats["stored_events"] == 1

        assert len(
            orchestrator.llm.requests
        ) == 2

        events = orchestrator.context.get_events()

        assert events[0]["status"] == "answered"

        assert (
            orchestrator.llm.requests[0]
            == orchestrator.llm.requests[1]
        )

        print("[PASSED] Automatic recovery")

    finally:

        await orchestrator.stop()


async def test_failed_question_preservation():

    print("\nTEST 2: Failed question preservation")

    orchestrator = await create_orchestrator(
        [
            LLMError(
                "No answer content received",
                "empty_response",
            ),
            LLMError(
                "No answer content received",
                "empty_response",
            ),
            "Here is a practical implementation example.",
        ]
    )

    try:

        original_question = (
            "How would you implement RAG?"
        )

        await submit_and_wait(
            orchestrator,
            original_question,
        )

        stats = orchestrator.get_statistics()

        assert stats["failed_turns"] == 1
        assert stats["retry_attempts"] == 1

        events = orchestrator.context.get_events()

        assert events[0]["status"] == "failed"

        assert (
            events[0]["transcript"]
            == original_question
        )

        assert (
            events[0]["error_type"]
            == "empty_response"
        )

        await submit_and_wait(
            orchestrator,
            "Can you give me a practical example?",
        )

        last_request = (
            orchestrator.llm.requests[-1]
        )

        assert any(
            message["role"] == "user"
            and message["content"] == original_question
            for message in last_request["history"]
        )

        assert not any(
            message["role"] == "assistant"
            for message in last_request["history"]
        )

        stats = orchestrator.get_statistics()

        assert stats["generated_answers"] == 1
        assert stats["failed_turns"] == 1
        assert stats["stored_events"] == 2

        print("[PASSED] Failed question preserved")

    finally:

        await orchestrator.stop()


async def test_rate_limit():

    print("\nTEST 3: Rate limit handling")

    orchestrator = await create_orchestrator(
        [
            LLMError(
                "Rate limit exceeded",
                "rate_limit",
                status_code=429,
                retry_after="2",
            ),
        ]
    )

    try:

        await submit_and_wait(
            orchestrator,
            "What is compound interest?",
        )

        stats = orchestrator.get_statistics()

        assert stats["retry_attempts"] == 0
        assert stats["failed_turns"] == 1

        assert len(
            orchestrator.llm.requests
        ) == 1

        events = orchestrator.context.get_events()

        assert events[0]["status"] == "failed"

        assert (
            events[0]["error_type"]
            == "rate_limit"
        )

        print("[PASSED] Rate limit handling")

    finally:

        await orchestrator.stop()


async def test_authentication_error():

    print("\nTEST 4: Authentication error")

    orchestrator = await create_orchestrator(
        [
            LLMError(
                "Invalid API credentials",
                "authentication",
                status_code=401,
            ),
        ]
    )

    try:

        await submit_and_wait(
            orchestrator,
            "Explain Python decorators.",
        )

        stats = orchestrator.get_statistics()

        assert stats["retry_attempts"] == 0
        assert stats["failed_turns"] == 1

        assert len(
            orchestrator.llm.requests
        ) == 1

        print("[PASSED] Authentication error")

    finally:

        await orchestrator.stop()


async def test_token_limit():

    print("\nTEST 5: Token limit handling")

    orchestrator = await create_orchestrator(
        [
            LLMError(
                "Completion token limit reached",
                "token_limit",
            ),
        ]
    )

    try:

        await submit_and_wait(
            orchestrator,
            "Explain distributed system architecture.",
        )

        stats = orchestrator.get_statistics()

        assert stats["retry_attempts"] == 0
        assert stats["failed_turns"] == 1

        events = orchestrator.context.get_events()

        assert (
            events[0]["error_type"]
            == "token_limit"
        )

        print("[PASSED] Token limit handling")

    finally:

        await orchestrator.stop()


async def test_retry_budget():

    print("\nTEST 6: Response deadline enforcement")

    orchestrator = await create_orchestrator(
        [
            "This response should exceed the deadline.",
        ]
    )

    # MockLLM takes 50 ms.
    # Set a shorter deadline to force a timeout.

    orchestrator.response_budget = 0.01

    try:

        await submit_and_wait(
            orchestrator,
            "Explain machine learning.",
        )

        stats = orchestrator.get_statistics()

        assert stats["retry_attempts"] == 0
        assert stats["failed_turns"] == 1

        events = orchestrator.context.get_events()

        assert (
            events[0]["error_type"]
            == "deadline_exceeded"
        )

        print("[PASSED] Response deadline enforcement")

    finally:

        await orchestrator.stop()


async def test_skipped_turn():

    print("\nTEST 7: Skipped turn preservation")

    orchestrator = await create_orchestrator(
        [
            "[NO_RESPONSE]",
            "Here is a practical example.",
        ]
    )

    try:

        await submit_and_wait(
            orchestrator,
            "Okay, understood.",
        )

        await submit_and_wait(
            orchestrator,
            "Can you give me an example?",
        )

        stats = orchestrator.get_statistics()

        assert stats["skipped_turns"] == 1
        assert stats["generated_answers"] == 1
        assert stats["stored_events"] == 2
        assert stats["failed_turns"] == 0

        last_request = (
            orchestrator.llm.requests[-1]
        )

        assert any(
            message["content"] == "Okay, understood."
            for message in last_request["history"]
        )

        events = orchestrator.context.get_events()

        assert events[0]["status"] == "skipped"
        assert events[1]["status"] == "answered"

        print("[PASSED] Skipped turn preservation")

    finally:

        await orchestrator.stop()


async def main():

    print("=" * 60)
    print("Phase 8.4: Orchestrator Recovery Tests")
    print("=" * 60)

    await test_successful_recovery()

    await test_failed_question_preservation()

    await test_rate_limit()

    await test_authentication_error()

    await test_token_limit()

    await test_retry_budget()

    await test_skipped_turn()

    print("\n" + "=" * 60)
    print("ALL 7 ORCHESTRATOR RECOVERY TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":

    try:

        asyncio.run(main())

    except Exception:

        logging.exception(
            "Orchestrator recovery test failed"
        )

        raise SystemExit(1)
