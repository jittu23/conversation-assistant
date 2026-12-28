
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

OUTPUT_FILE = Path(
    "recordings/parallel_stt_results.json"
)

BATCH_MS = 80


def load_audio():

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


def build_url(model, sample_rate):

    params = {
        "model": model,
        "encoding": "linear16",
        "sample_rate": sample_rate,
    }

    if model == "flux-general-en":

        endpoint = (
            "wss://api.deepgram.com/v2/listen"
        )

        params.update({
            "eot_threshold": 0.6,
            "eager_eot_threshold": 0.4,
            "eot_timeout_ms": 1500,
        })

    else:

        endpoint = (
            "wss://api.deepgram.com/v1/listen"
        )

        params.update({
            "language": "en",
            "channels": 1,
            "interim_results": "true",
            "punctuate": "true",
            "smart_format": "true",
            "endpointing": 300,
        })

    return endpoint + "?" + urlencode(params)


async def send_audio(
    flux_ws,
    nova_ws,
    audio,
    sample_rate,
    start_time,
):

    bytes_per_second = sample_rate * 2

    batch_size = (
        sample_rate * BATCH_MS // 1000
    ) * 2

    for offset in range(
        0,
        len(audio),
        batch_size,
    ):

        chunk = audio[
            offset:offset + batch_size
        ]

        target_time = (
            start_time
            + (offset + len(chunk))
            / bytes_per_second
        )

        remaining = (
            target_time - time.perf_counter()
        )

        if remaining > 0:

            await asyncio.sleep(remaining)

        await asyncio.gather(
            flux_ws.send(chunk),
            nova_ws.send(chunk),
        )

    print("\nAudio streaming completed.")

    close_message = json.dumps({
        "type": "CloseStream"
    })

    await asyncio.gather(
        flux_ws.send(close_message),
        nova_ws.send(close_message),
    )


async def receive_flux(
    websocket,
    start_time,
    events,
):

    async for message in websocket:

        data = json.loads(message)

        if data.get("type") in (
            "Error",
            "FatalError",
        ):

            raise RuntimeError(
                f"Flux error: {data}"
            )

        if data.get("type") != "TurnInfo":
            continue

        event = data.get("event")

        transcript = data.get(
            "transcript", ""
        ).strip()

        elapsed = (
            time.perf_counter() - start_time
        )

        record = {
            "model": "flux",
            "event": event,
            "received_at": elapsed,
            "turn_index": data.get(
                "turn_index"
            ),
            "transcript": transcript,
            "confidence": data.get(
                "end_of_turn_confidence"
            ),
            "audio_start": data.get(
                "audio_window_start"
            ),
            "audio_end": data.get(
                "audio_window_end"
            ),
            "words": data.get("words", []),
        }

        events.append(record)

        if event == "EagerEndOfTurn":

            print(
                f"[FLUX EAGER {elapsed:.3f}s] "
                f"{transcript}",
                flush=True,
            )

        elif event == "TurnResumed":

            print(
                f"[FLUX RESUMED {elapsed:.3f}s]",
                flush=True,
            )

        elif event == "EndOfTurn":

            print(
                f"[FLUX FINAL {elapsed:.3f}s] "
                f"{transcript}",
                flush=True,
            )


async def receive_nova(
    websocket,
    start_time,
    events,
):

    async for message in websocket:

        data = json.loads(message)

        if data.get("type") in (
            "Error",
            "FatalError",
        ):

            raise RuntimeError(
                f"Nova-3 error: {data}"
            )

        if data.get("type") != "Results":
            continue

        alternatives = (
            data.get("channel", {})
            .get("alternatives", [])
        )

        if not alternatives:
            continue

        alternative = alternatives[0]

        transcript = alternative.get(
            "transcript", ""
        ).strip()

        elapsed = (
            time.perf_counter() - start_time
        )

        is_final = data.get(
            "is_final", False
        )

        speech_final = data.get(
            "speech_final", False
        )

        audio_start = data.get("start")

        duration = data.get("duration")

        audio_end = None

        if (
            audio_start is not None
            and duration is not None
        ):

            audio_end = (
                audio_start + duration
            )

        record = {
            "model": "nova",
            "received_at": elapsed,
            "transcript": transcript,
            "is_final": is_final,
            "speech_final": speech_final,
            "confidence": alternative.get(
                "confidence"
            ),
            "audio_start": audio_start,
            "audio_end": audio_end,
            "words": alternative.get(
                "words", []
            ),
        }

        events.append(record)

        if is_final and transcript:

            print(
                f"[NOVA FINAL {elapsed:.3f}s] "
                f"{transcript}",
                flush=True,
            )


def compare_turns(flux_events, nova_events):

    flux_finals = [
        event
        for event in flux_events
        if event["event"] == "EndOfTurn"
        and event["transcript"]
    ]

    nova_finals = [
        event
        for event in nova_events
        if event["is_final"]
        and event["transcript"]
    ]

    comparisons = []

    print("\n" + "=" * 60)
    print("PARALLEL TRANSCRIPT COMPARISON")
    print("=" * 60)

    for index, flux in enumerate(
        flux_finals,
        start=1,
    ):

        flux_start = flux["audio_start"]
        flux_end = flux["audio_end"]

        matches = []

        if (
            flux_start is not None
            and flux_end is not None
        ):

            for nova in nova_finals:

                nova_start = nova["audio_start"]
                nova_end = nova["audio_end"]

                if (
                    nova_start is None
                    or nova_end is None
                ):
                    continue

                overlap = max(
                    0.0,
                    min(flux_end, nova_end)
                    - max(flux_start, nova_start),
                )

                if overlap > 0:

                    matches.append(nova)

        matches.sort(
            key=lambda event: event["audio_start"]
        )

        print(f"\nTurn {index}")
        print("-" * 60)

        print(
            "Flux:",
            flux["transcript"],
        )

        print(
            "Flux final time:",
            round(flux["received_at"], 3),
        )

        comparison = {
            "turn": index,
            "flux_transcript": flux["transcript"],
            "flux_final_time": flux["received_at"],
            "nova_transcript": None,
            "nova_final_time": None,
            "nova_delay": None,
            "matched_nova_segments": len(matches),
        }

        if matches:

            nova_transcript = " ".join(
                event["transcript"]
                for event in matches
            )

            nova_final_time = max(
                event["received_at"]
                for event in matches
            )

            delay = (
                nova_final_time
                - flux["received_at"]
            )

            comparison.update({
                "nova_transcript": nova_transcript,
                "nova_final_time": nova_final_time,
                "nova_delay": delay,
            })

            print(
                "Nova candidate:",
                nova_transcript,
            )

            print(
                "Nova final time:",
                round(nova_final_time, 3),
            )

            print(
                "Nova relative delay:",
                round(delay, 3),
                "seconds",
            )

        else:

            print(
                "Nova: No timestamp-aligned "
                "final segment found"
            )

        comparisons.append(comparison)

    return comparisons


async def main():

    if not Config.DEEPGRAM_API_KEY:

        raise ValueError(
            "Deepgram API key is missing"
        )

    audio, sample_rate = load_audio()

    duration = len(audio) / (
        sample_rate * 2
    )

    flux_events = []
    nova_events = []

    headers = {
        "Authorization":
            f"Token {Config.DEEPGRAM_API_KEY}"
    }

    flux_url = build_url(
        "flux-general-en",
        sample_rate,
    )

    nova_url = build_url(
        "nova-3",
        sample_rate,
    )

    print("=" * 60)
    print("Parallel Speech Recognition Benchmark")
    print("=" * 60)

    print("Audio file:", AUDIO_FILE)
    print("Audio duration:", duration)
    print("Sample rate:", sample_rate)

    print("\nConnecting both models...")

    async with (
        connect(
            flux_url,
            additional_headers=headers,
            open_timeout=15,
            close_timeout=5,
        ) as flux_ws,

        connect(
            nova_url,
            additional_headers=headers,
            open_timeout=15,
            close_timeout=5,
        ) as nova_ws,
    ):

        print("Both WebSockets connected.")

        start_time = time.perf_counter()

        tasks = [
            asyncio.create_task(
                send_audio(
                    flux_ws,
                    nova_ws,
                    audio,
                    sample_rate,
                    start_time,
                )
            ),
            asyncio.create_task(
                receive_flux(
                    flux_ws,
                    start_time,
                    flux_events,
                )
            ),
            asyncio.create_task(
                receive_nova(
                    nova_ws,
                    start_time,
                    nova_events,
                )
            ),
        ]

        try:

            await asyncio.wait_for(
                asyncio.gather(*tasks),
                timeout=duration + 30,
            )

        finally:

            for task in tasks:

                if not task.done():
                    task.cancel()

            await asyncio.gather(
                *tasks,
                return_exceptions=True,
            )

        total_time = (
            time.perf_counter() - start_time
        )

    comparisons = compare_turns(
        flux_events,
        nova_events,
    )

    delays = [
        item["nova_delay"]
        for item in comparisons
        if item["nova_delay"] is not None
    ]

    summary = {
        "audio_duration": duration,
        "total_session_time": total_time,
        "flux_events": len(flux_events),
        "nova_events": len(nova_events),
        "flux_final_turns": len(comparisons),
        "matched_turns": len(delays),
        "unmatched_turns":
            len(comparisons) - len(delays),
        "average_nova_delay":
            sum(delays) / len(delays)
            if delays else None,
        "maximum_nova_delay":
            max(delays)
            if delays else None,
        "nova_ready_before_flux":
            sum(delay <= 0 for delay in delays),
        "nova_ready_within_300ms":
            sum(delay <= 0.3 for delay in delays),
        "nova_ready_within_500ms":
            sum(delay <= 0.5 for delay in delays),
    }

    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    results = {
        "summary": summary,
        "comparisons": comparisons,
        "flux_events": flux_events,
        "nova_events": nova_events,
    }

    OUTPUT_FILE.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nResults saved to:", OUTPUT_FILE)


if __name__ == "__main__":

    asyncio.run(main())
