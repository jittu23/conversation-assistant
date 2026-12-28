
import asyncio
import json
import logging

import httpx

from app.core.llm_service import LLMService, LLMError


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logging.getLogger("httpx").setLevel(logging.WARNING)


def make_stream(*events):

    return (
        "".join(
            f"data: {json.dumps(event)}\n\n"
            for event in events
        )
        + "data: [DONE]\n\n"
    )


async def run_test(
    name,
    status_code,
    body,
    expected_error=None,
    expected_answer=None,
):

    llm = LLMService()

    await llm.client.aclose()

    def handler(request):

        return httpx.Response(
            status_code,
            text=body,
            headers={
                "Content-Type": "text/event-stream",
                "x-request-id": "test-request",
                "retry-after": "2",
            },
        )

    llm.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    )

    print(f"\nTesting: {name}")

    try:

        answer = await llm.generate_response(
            "Test question"
        )

        assert expected_error is None, (
            f"Expected error: {expected_error}"
        )

        assert answer == expected_answer

        print("Answer:", answer)

    except LLMError as error:

        assert error.error_type == expected_error, (
            f"Expected {expected_error}, "
            f"received {error.error_type}"
        )

        assert llm.last_error == expected_error

        if expected_error == "rate_limit":
            assert error.status_code == 429
            assert error.retry_after == "2"

        print("Detected error:", error.error_type)

    finally:

        await llm.close()

    print(f"[PASSED] {name}")


async def main():

    print("=" * 60)
    print("Phase 8.1: LLM Reliability Test")
    print("=" * 60)

    await run_test(
        name="Successful response",
        status_code=200,
        body=make_stream(
            {
                "choices": [
                    {
                        "delta": {
                            "content": "Test answer"
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 3,
                    "total_tokens": 13,
                },
            },
        ),
        expected_answer="Test answer",
    )

    await run_test(
        name="Token limit reached",
        status_code=200,
        body=make_stream(
            {
                "choices": [
                    {
                        "delta": {
                            "content": "Partial answer"
                        },
                        "finish_reason": "length",
                    }
                ]
            }
        ),
        expected_error="token_limit",
    )

    await run_test(
        name="Reasoning-only response",
        status_code=200,
        body=make_stream(
            {
                "choices": [
                    {
                        "delta": {
                            "reasoning_content": "Test metadata"
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
        ),
        expected_error="reasoning_only",
    )

    await run_test(
        name="Empty response",
        status_code=200,
        body=make_stream(
            {
                "choices": [
                    {
                        "delta": {},
                        "finish_reason": "stop",
                    }
                ]
            }
        ),
        expected_error="empty_response",
    )

    await run_test(
        name="Whitespace-only response",
        status_code=200,
        body=make_stream(
            {
                "choices": [
                    {
                        "delta": {
                            "content": "   \n"
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
        ),
        expected_error="empty_response",
    )

    await run_test(
        name="Rate limit error",
        status_code=429,
        body="Rate limit exceeded",
        expected_error="rate_limit",
    )

    await run_test(
        name="Authentication error",
        status_code=401,
        body="Unauthorized",
        expected_error="authentication",
    )

    await run_test(
        name="Provider error",
        status_code=503,
        body="Service unavailable",
        expected_error="provider_error",
    )

    await run_test(
        name="Unexpected stream termination",
        status_code=200,
        body=make_stream(
            {
                "choices": [
                    {
                        "delta": {
                            "content": "Partial answer"
                        }
                    }
                ]
            }
        ),
        expected_error="incomplete_stream",
    )

    await run_test(
        name="Malformed streaming JSON",
        status_code=200,
        body="data: invalid-json\n\n",
        expected_error="invalid_stream",
    )

    await run_test(
        name="Content filtering",
        status_code=200,
        body=make_stream(
            {
                "choices": [
                    {
                        "delta": {},
                        "finish_reason": "content_filter",
                    }
                ]
            }
        ),
        expected_error="content_filter",
    )

    print("\n" + "=" * 60)
    print("ALL 11 RELIABILITY TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":

    try:
        asyncio.run(main())

    except Exception:
        logging.exception("Reliability test failed")
        raise SystemExit(1)
