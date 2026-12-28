
import time
import wave

from pathlib import Path

from app.config import Config
from app.core.audio_capture import AudioCapture


def main():

    output_directory = Path("recordings")

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output_directory / "audio_quality_test.wav"
    )

    audio_capture = AudioCapture()

    duration = 45

    chunks = 0
    total_bytes = 0

    print("=" * 60)
    print("Microphone Audio Quality Test")
    print("=" * 60)

    print("Audio device:", Config.AUDIO_DEVICE)
    print("Input sample rate:", Config.INPUT_SAMPLE_RATE)
    print("Target sample rate:", Config.TARGET_SAMPLE_RATE)
    print("Recording duration:", duration, "seconds")

    print("\nRecording will begin in 3 seconds.")

    time.sleep(3)

    try:

        with wave.open(
            str(output_file),
            "wb",
        ) as wav_file:

            wav_file.setnchannels(1)

            wav_file.setsampwidth(2)

            wav_file.setframerate(
                Config.TARGET_SAMPLE_RATE
            )

            audio_capture.start()

            start_time = time.perf_counter()

            print("\nRecording started. Speak naturally.")

            while (
                time.perf_counter() - start_time
                < duration
            ):

                audio_chunk = audio_capture.read(
                    timeout=0.1
                )

                if audio_chunk is None:
                    continue

                wav_file.writeframes(
                    audio_chunk
                )

                chunks += 1

                total_bytes += len(
                    audio_chunk
                )

    finally:

        audio_capture.stop()

    recorded_duration = (
        total_bytes
        / (Config.TARGET_SAMPLE_RATE * 2)
    )

    print("\n" + "=" * 60)
    print("Recording completed")
    print("=" * 60)

    print("Audio chunks:", chunks)

    print("Total bytes:", total_bytes)

    print(
        "Recorded duration:",
        round(recorded_duration, 2),
        "seconds",
    )

    print(
        "Dropped chunks:",
        audio_capture.dropped_chunks,
    )

    print(
        "Audio status:",
        audio_capture.audio_status,
    )

    print(
        "Saved recording:",
        output_file.resolve(),
    )


if __name__ == "__main__":
    main()
