
import asyncio
import logging
import time

from app.config import Config
from app.core.llm_service import LLMService


logging.basicConfig(
    level=Config.LOG_LEVEL,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(message)s"
    )
)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


async def main():

    llm = LLMService()

    history = []

    print("\nReal-Time AI Assistant")
    print("=" * 60)
    print("Phase 4: Multi-Provider LLM Test")
    print(f"Provider: {llm.provider}")
    print(f"Model: {llm.model}")
    print("Type your question.")
    print("Type 'exit' to stop.")
    print("=" * 60)

    try:

        while True:

            question = await asyncio.to_thread(
                input,
                "\nYou: "
            )

            question = question.strip()

            if question.lower() in (
                "exit",
                "quit"
            ):
                break

            if not question:
                continue

            print("\nAI: ", end="", flush=True)

            start_time = time.perf_counter()

            response_parts = []

            try:

                async for token in llm.stream_response(
                    question,
                    history
                ):

                    print(
                        token,
                        end="",
                        flush=True
                    )

                    response_parts.append(token)

            except Exception as error:

                print(f"\nError: {error}")
                continue

            elapsed_time = (
                time.perf_counter() - start_time
            )

            answer = "".join(
                response_parts
            ).strip()

            print("\n")
            print("-" * 60)

            print(f"Provider: {llm.provider}")
            print(f"Model: {llm.model}")

            if llm.last_first_content_time is not None:

                print(
                    f"Time to first content: "
                    f"{llm.last_first_content_time:.3f} "
                    f"seconds"
                )

            print(
                f"Complete response time: "
                f"{elapsed_time:.3f} seconds"
            )

            print(
                f"Response length: "
                f"{len(answer.split())} words"
            )

            print(
                f"Finish reason: "
                f"{llm.last_finish_reason}"
            )

            if llm.last_finish_reason == "length":

                print(
                    "Warning: Response was truncated"
                )

            print("-" * 60)

            if answer and llm.last_finish_reason == "stop":

                history.append({
                    "role": "user",
                    "content": question
                })

                history.append({
                    "role": "assistant",
                    "content": answer
                })

                # Keep the last 10 exchanges
                history = history[-20:]

    finally:

        await llm.close()


if __name__ == "__main__":

    try:

        asyncio.run(main())

    except KeyboardInterrupt:

        print("\nApplication stopped.")

    except Exception as error:

        logging.error(
            "Application failed: %s",
            error
        )
