
import asyncio
import json
import time
import wave

from pathlib import Path
from urllib.parse import urlencode

from websockets.asyncio.client import connect

from app.config import Config


AUDIO_FILE = Path(
    "recordings/audio_quality_test.wav"
)

BATCH_MS = 80


def load_audio():

    if not AUDIO_FILE.exists():

        raise FileNotFoundError(
            f"Audio file not found: {AUDIO_FILE}"
        )

    with wave.open(str(AUDIO_FILE), "rb") as wav:

        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()

        audio = wav.readframes(
            wav.getnframes()
        )

    if channels != 1 or sample_width != 2:

        raise ValueError(
            "Expected mono 16-bit PCM audio"
        )

    return audio, sample_rate


async def benchmark_model(
    model_name,
    audio,
    sample_rate,
):

    is_flux = model_name == "flux-general-en"

    params = {
        "model": model_name,
        "encoding": "linear16",
        "sample_rate": sample_rate,
    }

    if is_flux:

        endpoint = "wss://api.deepgram.com/v2/listen"

        params.update({
            "eot_threshold": 0.6,
            "eager_eot_threshold": 0.4,
            "eot_timeout_ms": 1500,
        })

    else:

        endpoint = "wss://api.deepgram.com/v1/listen"

        params.update({
            "language": "en",
            "channels": 1,
            "interim_results": "true",
            "punctuate": "true",
            "smart_format": "true",
            "endpointing": 300,
        })

    url = (
        endpoint + "?" + urlencode(params)
    )

    headers = {
        "Authorization":
            f"Token {Config.DEEPGRAM_API_KEY}"
    }

    transcripts = []

    first_transcript_time = None

    batch_size = (
        sample_rate * BATCH_MS // 1000
    ) * 2

    print("\n" + "=" * 60)
    print("Testing model:", model_name)
    print("=" * 60)

    async with connect(
        url,
        additional_headers=headers,
        open_timeout=15,
        close_timeout=5,
    ) as websocket:

        start_time = time.perf_counter()

        async def send_audio():

            for offset in range(
                0,
                len(audio),
                batch_size,
            ):

                chunk = audio[
                    offset:offset + batch_size
                ]

                await websocket.send(chunk)

                # Simulate real-time microphone audio.
                await asyncio.sleep(
                    len(chunk) / (sample_rate * 2)
                )

            await websocket.send(
                json.dumps({
                    "type": "CloseStream"
                })
            )

        async def receive_transcripts():

            nonlocal first_transcript_time

            async for message in websocket:

                data = json.loads(message)

                message_type = data.get("type")

                if message_type in (
                    "Error",
                    "FatalError",
                ):

                    raise RuntimeError(
                        f"Deepgram error: {data}"
                    )

                if is_flux:

                    if message_type != "TurnInfo":
                        continue

                    event = data.get("event")

                    transcript = data.get(
                        "transcript", ""
                    ).strip()

                    is_final = (
                        event == "EndOfTurn"
                    )

                else:

                    if message_type != "Results":
                        continue

                    alternatives = (
                        data.get("channel", {})
                        .get("alternatives", [])
                    )

                    if not alternatives:
                        continue

                    transcript = alternatives[0].get(
                        "transcript", ""
                    ).strip()

                    is_final = data.get(
                        "is_final", False
                    )

                if not transcript:
                    continue

                elapsed = (
                    time.perf_counter()
                    - start_time
                )

                if first_transcript_time is None:

                    first_transcript_time = elapsed

                if is_final:

                    transcripts.append(transcript)

                    print(
                        f"[FINAL {elapsed:.3f}s] "
                        f"{transcript}",
                        flush=True,
                    )

        sender = asyncio.create_task(
            send_audio()
        )

        receiver = asyncio.create_task(
            receive_transcripts()
        )

        try:

            await asyncio.wait_for(
                asyncio.gather(
                    sender,
                    receiver,
                ),
                timeout=60,
            )

        finally:

            for task in (sender, receiver):

                if not task.done():
                    task.cancel()

            await asyncio.gather(
                sender,
                receiver,
                return_exceptions=True,
            )

        total_time = (
            time.perf_counter()
            - start_time
        )

    return {
        "model": model_name,
        "first_transcript_time":
            first_transcript_time,
        "total_session_time": total_time,
        "final_segments": len(transcripts),
        "transcript": " ".join(transcripts),
    }


async def main():

    if not Config.DEEPGRAM_API_KEY:

        raise ValueError(
            "Deepgram API key is missing"
        )

    audio, sample_rate = load_audio()

    duration = len(audio) / (
        sample_rate * 2
    )

    print("=" * 60)
    print("Speech Recognition Benchmark")
    print("=" * 60)

    print("Audio file:", AUDIO_FILE)
    print("Sample rate:", sample_rate)
    print("Audio duration:", duration)

    results = []

    models = [
        "flux-general-en",
        "nova-3",
    ]

    for model in models:

        try:

            result = await benchmark_model(
                model,
                audio,
                sample_rate,
            )

            results.append(result)

        except Exception as error:

            print(
                f"[ERROR] {model}: {error}"
            )

            results.append({
                "model": model,
                "error": str(error),
            })

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    for result in results:

        print(
            json.dumps(
                result,
                indent=2,
                ensure_ascii=False,
            )
        )

    output_file = Path(
        "recordings/stt_benchmark_results.json"
    )

    output_file.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nResults saved to:", output_file)


if __name__ == "__main__":

    asyncio.run(main())
