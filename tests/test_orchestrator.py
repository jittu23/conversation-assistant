
import asyncio
import logging

from app.config import Config
from app.core.orchestrator import Orchestrator


logging.basicConfig(
    level=Config.LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


async def main():

    orchestrator = Orchestrator()

    print("\nReal-Time AI Assistant")
    print("=" * 60)
    print("Phase 6: Asynchronous Orchestrator")
    print("Test Mode: Natural Conversation")
    print("Provider: Cerebras")
    print("=" * 60)

    await orchestrator.start()

    try:

        test_transcripts = [
            ("What is RAG?", 5),
            ("Okay, understood.", 3),
            ("Can you give me a practical example?", 7),
            ("Let me think for a moment.", 4),
            ("How is it different from fine-tuning?", 6),
            ("What is compound interest?", 5),
            ("Okay, thank you.", 0)
        ]

        for transcript, delay in test_transcripts:

            print(
                f"\n[SUBMITTING] {transcript}",
                flush=True
            )

            accepted = orchestrator.submit_turn(
                transcript
            )

            if not accepted:
                raise RuntimeError(
                    "Transcript submission failed"
                )

            await asyncio.sleep(delay)

        print(
            "\nAll transcripts submitted.",
            flush=True
        )

        print(
            "Waiting for processing to complete...",
            flush=True
        )

        await orchestrator.turn_queue.join()

        print("\nSession Statistics")
        print("=" * 60)

        statistics = orchestrator.get_statistics()

        for key, value in statistics.items():

            print(f"{key}: {value}")

        print("=" * 60)

        assert statistics["processed_turns"] == 7, (
            "Not all turns were processed"
        )

        assert statistics["generated_answers"] == 4, (
            "Unexpected answer count"
        )

        assert statistics["skipped_turns"] == 3, (
            "Unexpected skipped turn count"
        )

        assert statistics["failed_turns"] == 0, (
            "One or more turns failed"
        )

        assert statistics["dropped_turns"] == 0, (
            "One or more turns were dropped"
        )

        assert statistics["pending_turns"] == 0, (
            "Unprocessed turns remain"
        )

        assert statistics["stored_exchanges"] == 4, (
            "Unexpected conversation history count"
        )

        print(
            "Orchestrator pipeline test passed."
        )

    finally:

        await orchestrator.stop()


if __name__ == "__main__":

    try:

        asyncio.run(main())

    except KeyboardInterrupt:

        print("\nApplication stopped.")

    except Exception:

        logger = logging.getLogger(__name__)

        logger.exception("Application failed")

        raise SystemExit(1)
