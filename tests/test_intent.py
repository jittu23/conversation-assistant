
import asyncio
import logging
import time

from app.config import Config
from app.core.llm_service import LLMService
from app.core.context_manager import ContextManager
from app.core.question_detector import QuestionDetector


logging.basicConfig(
    level=Config.LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


async def main():

    llm = LLMService()
    context = ContextManager(max_turns=10)
    detector = QuestionDetector()

    turn_id = 0

    print("\nReal-Time AI Assistant")
    print("=" * 60)
    print("Phase 5: Semantic Intent Detection")
    print(f"Provider: {llm.provider}")
    print(f"Model: {llm.model}")
    print("Enter natural conversational sentences.")
    print("Type 'exit' to stop.")
    print("=" * 60)

    try:

        while True:

            transcript = await asyncio.to_thread(
                input,
                "\nSpeaker: "
            )

            if transcript.strip().lower() in (
                "exit", "quit"
            ):
                break

            turn_id += 1

            result = detector.evaluate(
                transcript=transcript,
                turn_id=turn_id
            )

            if not result.should_process:

                print(
                    f"[SKIPPED] {result.reason}"
                )

                continue

            detector.mark_processed(turn_id)

            start_time = time.perf_counter()

            try:

                response = await llm.generate_response(
                    question=result.text,
                    history=context.get_history()
                )

                elapsed = (
                    time.perf_counter() - start_time
                )

                if llm.last_finish_reason != "stop":

                    print(
                        "[INCOMPLETE] Response discarded."
                    )

                    continue

                if detector.is_skip_response(response):

                    print(
                        "[SKIPPED] No response required."
                    )

                    intent = "NO_RESPONSE"

                else:

                    print(f"\nAI: {response}")

                    context.add_exchange(
                        question=result.text,
                        answer=response
                    )

                    intent = "RESPOND"

                print("\n" + "-" * 60)
                print(f"Intent: {intent}")

                if llm.last_first_content_time is not None:

                    print(
                        "Time to first content: "
                        f"{llm.last_first_content_time:.3f} "
                        "seconds"
                    )

                print(
                    f"Complete response time: "
                    f"{elapsed:.3f} seconds"
                )

                print(
                    f"Stored exchanges: "
                    f"{context.get_turn_count()}"
                )

                print(
                    f"Finish reason: "
                    f"{llm.last_finish_reason}"
                )

                print("-" * 60)

            except Exception as error:

                logging.error(
                    "Intent processing failed: %s",
                    error
                )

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
