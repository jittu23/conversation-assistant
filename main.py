import asyncio
import logging
import json

from app.config import Config
from app.core.audio_capture import AudioCapture
from app.core.speech_to_text import SpeechToText
from app.core.orchestrator import Orchestrator

logging.basicConfig(
    level=Config.LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


async def main():
    audio_capture = AudioCapture()
    orchestrator = Orchestrator()
    speech_to_text = SpeechToText(
        audio_capture=audio_capture,
        on_timed_transcript=orchestrator.submit_turn,
    )

    print("\nReal-Time AI Assistant")
    print("=" * 60)
    print("Phase 10: End-to-End Latency Measurement")
    print("Speech models: Deepgram Flux + Nova-3")
    print(f"LLM Provider: {orchestrator.llm.provider}")
    print(f"LLM Model: {orchestrator.llm.model}")
    print("=" * 60)
    print("\nMicrophone input enabled for authorized conversations.")
    print("Audio is sent to two Deepgram streams; answers go through the configured LLM.")
    print("Speak naturally. Press Ctrl+C to stop.\n")

    try:
        await orchestrator.start()
        await speech_to_text.run()
    finally:
        audio_capture.stop()
        await orchestrator.stop()

        print("\nSession Summary")
        print("=" * 60)
        print("Flux audio batches:", speech_to_text.chunks_sent)
        print("Flux audio bytes:", speech_to_text.bytes_sent)
        print("Nova audio batches:", speech_to_text.nova_chunks_sent)
        print("Nova audio bytes:", speech_to_text.nova_bytes_sent)
        print("Dropped audio chunks:", audio_capture.dropped_chunks)
        print("Audio status:", audio_capture.audio_status)
        print("Final transcription turns:", speech_to_text.final_turns)
        print("Submitted transcription turns:", speech_to_text.submitted_turns)
        print("Rejected transcription turns:", speech_to_text.rejected_turns)
        print("Alignment sources:", dict(speech_to_text.alignment_sources))
        count = sum(speech_to_text.alignment_sources.values())
        if count:
            average_ms = speech_to_text.alignment_wait_total / count * 1000
            max_ms = speech_to_text.alignment_wait_max * 1000
            print(f"Average alignment delay: {average_ms:.1f} ms")
            print(f"Maximum alignment delay: {max_ms:.1f} ms")

        print("\nConversation Statistics")
        print("-" * 60)
        for key, value in orchestrator.get_statistics().items():
            print(f"{key}: {value}")
        print("=" * 60)
        print("\nEnd-to-End Latency Summary")
        print("=" * 60)
        print(json.dumps(orchestrator.latency.summary(), indent=2))
        print("=" * 60)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nApplication stopped.")
    except Exception:
        logger.exception("Application failed")
        raise SystemExit(1)
